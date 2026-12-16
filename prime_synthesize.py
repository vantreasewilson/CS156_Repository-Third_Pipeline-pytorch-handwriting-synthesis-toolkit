import argparse
import json
import os
import textwrap

import numpy as np
import torch

from handwriting_synthesis import data, utils
from handwriting_synthesis.sampling import HandwritingSynthesizer

# Measured from the pretrained model's own output, in its coordinate units.
POINT_SPACING = 17.0   # typical distance between consecutive pen points
INK_PER_CHAR = 420.0   # typical pen-down path length per character


def load_sample(path):
    if path.lower().endswith((".png", ".jpg", ".jpeg", ".heic", ".pdf")):
        raise SystemExit("Images can't be used: the model needs the pen's path, not pixels. "
                         "Record a sample with capture_handwriting.py instead.")
    with open(path) as f:
        sample = json.load(f)
    
    strokes = np.array([])
    text = ""
        for entry in sample:
            text += entry["text"]
            for s in entry["strokes"]:
                temp = np.array(s, dtype = float)[:, :2]
                strokes = np.append(strokes, temp)
    
    if not strokes:
        raise SystemExit(f"No strokes found in {path}")
    
    return text, strokes

  

  '''
  for s in sample["strokes"]:

    temp = np.array(s, dtype = float)[:, :2]
    strokes.append(temp)

  #strokes = [np.array(s, dtype = float)[:, :2] for s in sample["strokes"] if len(s)]'''
  return text, strokes


def smooth(stroke):
    """Light 3-point average to remove mouse/touch jitter; endpoints are kept."""
    if len(stroke) < 3:
        return stroke
    out = stroke.copy()
    out[1:-1] = (stroke[:-2] + 2 * stroke[1:-1] + stroke[2:]) / 4
    return out


def resample(stroke, spacing):
    """Return points evenly spaced along the stroke's path."""
    seg = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    stroke = stroke[np.r_[True, seg > 0]]
    if len(stroke) < 2:
        return stroke
    dist = np.r_[0, np.cumsum(seg[seg > 0])]
    n = max(2, int(round(dist[-1] / spacing)) + 1)
    at = np.linspace(0, dist[-1], n)
    return np.stack([np.interp(at, dist, stroke[:, i]) for i in range(2)], axis=1)


def preprocess(strokes, text, size):
    """Canvas pixels -> (x, y, end_of_stroke) offsets on the model's scale."""
    strokes = [smooth(s) for s in strokes]
    ink = sum(np.linalg.norm(np.diff(s, axis=0), axis=1).sum() for s in strokes)
    if ink == 0:
        raise SystemExit("The sample contains only dots.")
    scale = size * INK_PER_CHAR * len(text) / ink

    points = []
    for s in strokes:
        s = resample(s * scale, POINT_SPACING)
        points += [(x, y, 0) for x, y in s[:-1]] + [(s[-1][0], s[-1][1], 1)]
    return torch.tensor(data.to_offsets(points), dtype=torch.float32)


@torch.no_grad()
def generate(synth, primer, prime_text, line):
    """Feed the sample through the network, then let it keep writing `line`.

    Returns (offsets, finished, attention_position_after_priming).
    """
    model = synth.model
    full_text = prime_text + " " + line + "  "
    c = data.transcriptions_to_tensor(synth.tokenizer, [full_text])
    length = c.shape[1]

    w = model.get_initial_window(1)
    k = torch.zeros(1, model.gaussian_components)
    h1_state, h2_state, h3_state = model.get_all_initial_states(1)

    def step(point):
        nonlocal w, k, h1_state, h2_state, h3_state
        x = point.view(1, 1, 3)
        h1, h1_state = model.lstm1(torch.cat([x, w], dim=-1), h1_state)
        phi, k = model.window(h1, c, k)
        w = model.window.matmul_3d(phi, c)
        mixture, h2_state, h3_state = model.compute_mixture(x, h1, w, h2_state, h3_state)
        return model.squeeze(mixture), phi[0, 0]

    # 1) Priming: the inputs are your real pen points, nothing is sampled.
    primer = (primer - synth.mu) / synth.sd
    for point in torch.cat([torch.zeros(1, 3), primer]):
        mixture, phi = step(point)
    primed_position = int(phi.argmax())

    # 2) Generation: each sampled point becomes the next input.
    outputs, finished = [], False
    for _ in range(60 * len(line) + 100):
        point = model.get_mean_prediction(mixture, stochastic=True)
        mixture, phi = step(point)
        at_end = phi[length - 1] > 0.8 or (int(phi.argmax()) == length - 1 and point[2] > 0.5)
        if at_end:
            point[2] = 1.0
        outputs.append(point)
        if at_end:
            finished = True
            break

    return torch.stack(outputs) * synth.sd + synth.mu, finished, primed_position


def check_characters(synth, text, what):
    unknown = sorted(set(text) - set(synth.tokenizer.charset))
    if unknown:
        raise SystemExit(f"{what} has characters this model can't write: {' '.join(unknown)}")


def clean(text):
    for old, new in {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                     "\u2013": "-", "\u2014": "-", "\t": " "}.items():
        text = text.replace(old, new)
    return text


def main():
    parser = argparse.ArgumentParser(description="Handwriting synthesis primed with your handwriting")
    parser.add_argument("model_path", help="e.g. checkpoints/Epoch_56")
    parser.add_argument("--sample", required=True, help="JSON recording of your handwriting")
    parser.add_argument("--sample_text", help="What the sample says (defaults to the text in the JSON)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Text to generate")
    source.add_argument("--text_file", help="Path to a .txt file to generate")
    parser.add_argument("-b", "--bias", type=float, default=0.5, help="Higher is neater, lower is more varied")
    parser.add_argument("--trials", type=int, default=3, help="Number of versions to generate")
    parser.add_argument("--size", type=float, default=1.0, help="Rescales your sample before priming")
    parser.add_argument("--line_chars", type=int, default=30, help="Maximum characters per output line")
    parser.add_argument("--thickness", type=int, default=5, help="Line thickness in pixels")
    parser.add_argument("--samples_dir", default="samples", help="Output directory")
    parser.add_argument("--seed", type=int, help="Set for repeatable results")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    synth = HandwritingSynthesizer.load(args.model_path, torch.device("cpu"), args.bias)

    stored_text, strokes = load_sample(args.sample)
    prime_text = clean(args.sample_text or stored_text or "").strip()
    if not prime_text:
        raise SystemExit("Pass --sample_text with the exact words in your sample.")

    if args.text_file:
        with open(args.text_file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = args.text
    text = clean(text)

    lines = []
    for paragraph in text.splitlines():
        lines += textwrap.wrap(paragraph, args.line_chars)
    if not lines:
        raise SystemExit("There is no text to generate.")

    check_characters(synth, prime_text, "The sample text")
    check_characters(synth, "".join(lines), "The text to generate")

    primer = preprocess(strokes, prime_text, args.size)
    print(f"Sample: {len(prime_text)} characters, {len(primer)} pen points")
    if len(primer) > 700:
        print("Warning: long sample. The model was trained on at most 700 points; 2-4 words works best.")

    os.makedirs(args.samples_dir, exist_ok=True)
    # What the model actually receives. It should look like what you wrote.
    utils.visualize_strokes(primer, os.path.join(args.samples_dir, "sample_as_seen_by_model.png"),
                            lines=True, thickness=args.thickness * 2)

    for trial in range(1, args.trials + 1):
        images = []
        for number, line in enumerate(lines, 1):
            # Retry if the model never reaches the end of the line.
            for attempt in range(3):
                points, finished, position = generate(synth, primer, prime_text, line)
                if finished:
                    break
            if not finished:
                print(f"Warning: line {number} may be incomplete. Try a higher -b.")
            if trial == 1 and number == 1 and abs(position - len(prime_text)) > 4:
                print(f"Warning: after reading your sample the model was at character {position} of "
                      f"{len(prime_text)}. Check --sample_text, or re-record and try --size 0.8 or 1.2.")
            images.append(utils.create_strokes_png(points, lines=True, shrink_factor=2,
                                                   suppress_errors=False, thickness=args.thickness))

        path = os.path.join(args.samples_dir, f"primed_{trial}.png")
        utils.merge_images(*images).save(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
