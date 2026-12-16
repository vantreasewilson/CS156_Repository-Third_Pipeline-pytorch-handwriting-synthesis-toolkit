import json
import os
import time
import tkinter as tk
from tkinter import messagebox


class HandwritingCollector:

  def __init__(self, root, filename="handwriting_samples.json"):
    self.root = root
    self.root.title("Trackpad Handwriting Collector")
    self.filename = filename

    # Data storage
    self.strokes = []
    self.current_stroke = []
    self.start_time = None

    # UI Setup
    self.setup_ui()

  def setup_ui(self):
    # Top frame for label input
    control_frame = tk.Frame(self.root, pady=10)
    control_frame.pack()

    tk.Label(control_frame, text="Character/Word Label:").pack(
        side=tk.LEFT, padx=5
    )
    self.label_entry = tk.Entry(control_frame, width=15, font=("Arial", 14))
    self.label_entry.pack(side=tk.LEFT, padx=5)

    # Drawing Canvas
    self.canvas = tk.Canvas(
        self.root, width=400, height=400, bg="white", cursor="cross"
    )
    self.canvas.pack(padx=10, pady=5)

    # Bind trackpad/mouse events
    self.canvas.bind("<ButtonPress-1>", self.on_press)
    self.canvas.bind("<B1-Motion>", self.on_drag)
    self.canvas.bind("<ButtonRelease-1>", self.on_release)

    # Bottom frame for buttons
    btn_frame = tk.Frame(self.root, pady=10)
    btn_frame.pack()

    tk.Button(
        btn_frame,
        text="Save Sample",
        command=self.save_sample,
        bg="#4CAF50",
        fg="white",
        width=12,
    ).pack(side=tk.LEFT, padx=5)
    tk.Button(
        btn_frame, text="Clear Canvas", command=self.clear_canvas, width=12
    ).pack(side=tk.LEFT, padx=5)

  def on_press(self, event):
    if self.start_time is None:
      self.start_time = time.time()
    self.current_stroke = []
    self.record_point(event.x, event.y)

  def on_drag(self, event):
    if self.current_stroke:
      last_x, last_y, _ = self.current_stroke[-1]
      # Draw line on canvas for visual feedback
      self.canvas.create_line(
          last_x,
          last_y,
          event.x,
          event.y,
          width=4,
          fill="black",
          capstyle=tk.ROUND,
          smooth=True,
      )
    self.record_point(event.x, event.y)

  def on_release(self, event):
    if self.current_stroke:
      self.strokes.append(self.current_stroke)
      self.current_stroke = []

  def record_point(self, x, y):
    # Store normalized coordinates (0.0 to 1.0) and relative timestamp
    norm_x = round(x / 400.0, 4)
    norm_y = round(y / 400.0, 4)
    timestamp = round(time.time() - self.start_time, 4)
    self.current_stroke.append([norm_x, norm_y, timestamp])

  def clear_canvas(self):
    self.canvas.delete("all")
    self.strokes = []
    self.current_stroke = []
    self.start_time = None

  def save_sample(self):
    label = self.label_entry.get().strip()
    if not label:
      messagebox.showwarning(
          "Missing Label",
          "Please enter a label (e.g., 'a', '7', 'hello') before saving.",
      )
      return
    if not self.strokes:
      messagebox.showwarning(
          "Empty Canvas", "Please draw something before saving."
      )
      return

    sample_data = {
        "label": label,
        "canvas_size":[400,400],
        "strokes": self.strokes,
    }

    # Load existing data if file exists, otherwise start a new list
    if os.path.exists(self.filename):
      with open(self.filename, "r") as f:
        try:
          data = json.load(f)
        except json.JSONDecodeError:
          data = []
    else:
      data = []

    data.append(sample_data)

    with open(self.filename, "w") as f:
      json.dump(data, f, indent=2)

    print(f"Saved sample for '{label}' ({len(self.strokes)} strokes).")
    self.clear_canvas()


if __name__ == "__main__":
  root = tk.Tk()
  app = HandwritingCollector(root)
  root.mainloop()
