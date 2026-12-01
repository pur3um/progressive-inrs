#!/usr/bin/env bash
# Download the 24 Kodak images into data/kodak/ and check them against reference checksums.
# If the download fails, put the PNGs into data/kodak/ manually and run with VERIFY_ONLY=1.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}
KODAK_DIR=${KODAK_DIR:-data/kodak}
BASE_URL=${BASE_URL:-https://r0k.us/graphics/kodak/kodak}
mkdir -p "${KODAK_DIR}"

if [ "${VERIFY_ONLY:-0}" != "1" ]; then
  for i in $(seq -w 1 24); do
    f="${KODAK_DIR}/kodim${i}.png"
    if [ -s "${f}" ]; then echo "exists: ${f}"; continue; fi
    echo "downloading kodim${i}.png"
    curl -fsSL -o "${f}.part" "${BASE_URL}/kodim${i}.png" && mv "${f}.part" "${f}" \
      || { rm -f "${f}.part"; echo "  failed (see the manual-download note at the top of this script)"; }
  done
fi

# Pixel-level check (decoded RGB uint8 array, so PNG re-encodings with identical pixels also pass).
"${PYTHON}" - "${KODAK_DIR}" <<'PY'
import hashlib, os, sys
import numpy as np
from PIL import Image

EXPECTED = {
    "kodim01.png": "f17f539336e1fe71bd28ba90157b91b3", "kodim02.png": "4765dc6d94496a38af372f8ec07ad645",
    "kodim03.png": "a55e6096105b082199996a511b3e055d", "kodim04.png": "1b587d34ecf0213a3fa7357660b70152",
    "kodim05.png": "50f1d43a4ddfd0091797109bf3a29fc8", "kodim06.png": "e0b262ddccea074beb11e605811d22f8",
    "kodim07.png": "a21ef695052bc9a6cfa00c2ac2a8f9d4", "kodim08.png": "92ff26c4906fb8a3a5df49888fb074bc",
    "kodim09.png": "3c5ed9abbb1f4d6cd228b999261a81ac", "kodim10.png": "432ca3b9026c58b838342b0d5e7d03ae",
    "kodim11.png": "533fc5ec22929f05fe37fe996d1db8ec", "kodim12.png": "2226c207edd7c74f14febc396a67b950",
    "kodim13.png": "ac707a042c0b1dbe63de3237e6e421b0", "kodim14.png": "d6e9969772930746d2b56f99f7a39afd",
    "kodim15.png": "b2f5b393a58e06dbb57036582db59c0b", "kodim16.png": "7b60e16d0bf06e9865400862a123bf1b",
    "kodim17.png": "af66528626e473ce4c47f02f3fc88894", "kodim18.png": "790d5ca05e8d35a568bd7c4511913ed8",
    "kodim19.png": "c9dca5fcde031736c5ddd0ba1c882231", "kodim20.png": "50b3f28f8f598bbbc1b273a3a387b867",
    "kodim21.png": "ac884f8fa782cb45aa75650c2444e7f4", "kodim22.png": "8affcc59520b68b2011dcc9d42f851ea",
    "kodim23.png": "c0656bfaceab3954fd46ff4af81a7a86", "kodim24.png": "cd29089317cd16fb5ae6496061cfbf35",
}
root, bad = sys.argv[1], 0
for name, md5 in EXPECTED.items():
    path = os.path.join(root, name)
    try:
        arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    except Exception as e:  # missing or not an image (e.g. an HTML error page)
        print(f"MISSING/INVALID {name}: {e}")
        bad += 1
        continue
    got = hashlib.md5(arr.tobytes()).hexdigest()
    if got != md5:
        print(f"MISMATCH {name}: pixels differ from the reference images")
        bad += 1
print("All 24 Kodak images verified." if bad == 0 else f"{bad} image(s) missing or different.")
sys.exit(1 if bad else 0)
PY
