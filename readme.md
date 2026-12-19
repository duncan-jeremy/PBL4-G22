## How to Use

Note: we are *required* to use 2 MacBooks; I wrote a much simpler version for 1 MacBook but we're not allowed to use that.

### Step 1 — Calibrate
> [!NOTE]
> Calibration only needs to be repeated if the projectors are moved/rotated/zoomed/etc.

Run the following commands on the respective MacBooks.

**Left MacBook:**
```bash
uv run --with opencv-python python startprojector.py --calibrate
```

**Right MacBook:**
```bash
uv run --with opencv-python python startprojector.py --pattern
```

Follow the on-screen prompts:

1. Right MacBook: Press <kbd>Space</kbd> to switch to black.
2. Left MacBook: Press <kbd>Enter</kbd> to capture the left projection.
3. Right MacBook: Press <kbd>Space</kbd> to switch to checkerboard.
4. Left MacBook: Press <kbd>Enter</kbd> to capture the right projection.
5. AirDrop the generated `config.json` from the left MacBook to the right MacBook, replacing the existing file.

### Step 2 — Display
> [!NOTE]
> Replace ```image.jpg``` with the appropriate filename.   

**Left MacBook:**
```bash
uv run --with opencv-python python startprojector.py -left image.jpg
```

**Right MacBook:**
```bash
uv run --with opencv-python python startprojector.py -right image.jpg
```
