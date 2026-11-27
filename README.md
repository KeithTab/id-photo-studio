# ID Photo Studio

A small Python tool that turns a portrait into a **480 × 640 ID photo** for Chinese higher-education self-study exam registration.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

It removes the background with [ISNet](https://github.com/danielgatis/rembg), centres the subject with a face detector, and writes a 300 DPI JPEG sized for the usual 20–40 KB upload limit.

![ID photo framing guide](docs/layout-guide.png)

## Features

- AI background removal — no green screen needed
- Blue, white, or light-grey backgrounds
- Automatic, face-aware crop and scale
- 480 × 640 px, 300 DPI, 24-bit JPEG
- Quality search to keep the file between 20 KB and 40 KB
- One command, no GUI, CPU only

## Requirements

- Python 3.10+
- About 200 MB of free disk space for the model
- A clear, front-facing source portrait

## Installation

```bash
git clone https://github.com/KeithTab/id-photo-studio.git
cd id-photo-studio

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

The first run downloads `isnet-general-use.onnx` (about 178 MB) to `models/`.

## Usage

```bash
python id_photo.py portrait.jpg --bg blue white
```

This creates:

```text
portrait_blue_480x640.jpg
portrait_white_480x640.jpg
```

Useful options:

| Option | Default | Description |
| --- | --- | --- |
| `--bg` | `blue white` | One or more backgrounds: `blue`, `white`, `gray` |
| `--out-dir` | `.` | Output directory |
| `--face-width` | `220` | Target cheek-to-cheek width in pixels |
| `--model` | `models/isnet-general-use.onnx` | Path to the ONNX model |

Example with a custom output folder:

```bash
python id_photo.py portrait.jpg --bg blue --out-dir examples
```

## Output Specification

| Property | Value |
| --- | --- |
| Dimensions | 480 × 640 px |
| Resolution | 300 DPI |
| Colour | 24-bit RGB (JPEG) |
| File size | 20–40 KB |
| Head top | 50–110 px from the top edge |
| Eye line | 200–300 px from the top edge |
| Face width | 180–300 px |

The framing rules are illustrated in [docs/layout-guide.png](docs/layout-guide.png).

## How It Works

1. **Segment** — ISNet produces a soft alpha matte around the person.
2. **Measure** — OpenCV finds the face and estimates the eye line; the alpha matte gives the top of the hair.
3. **Compose** — the subject is scaled and centred on a uniform background at 2× resolution.
4. **Encode** — the result is downsampled to 480 × 640 and encoded at the highest JPEG quality that stays under 40 KB.

## Tips for a Good Source Photo

- Face the camera directly, with both eyes open and a neutral expression.
- Use soft, even lighting; avoid strong shadows on one side of the face.
- Keep hair away from the eyebrows and ears.
- Wear the same glasses you normally wear, but avoid tinted lenses and strong reflections.
- Wear a plain top that contrasts with the background.

## Limitations

- This tool handles **background replacement and framing**. It does not repair blown-out hair, remove glasses glare, change eye colour, or reshape the face.
- Face detection expects a clear frontal face. If it fails, crop the portrait closer and try again.
- Always check the current requirements of the receiving authority before uploading.
- Only process photos of people who have given you permission to do so.

## Project Structure

```text
id-photo-studio/
├── id_photo.py          # CLI pipeline
├── requirements.txt
├── docs/
│   └── layout-guide.png
├── examples/            # Optional input/output examples
├── LICENSE
└── README.md
```

`examples/` is intentionally empty. Add your own before/after pairs there if you want to show results, but do not commit personal photos without permission.

## License

MIT — see [LICENSE](LICENSE).
