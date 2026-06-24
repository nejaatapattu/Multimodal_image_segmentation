import cv2
import matplotlib.pyplot as plt
import albumentations as A
import random
import numpy as np
from imagecorruptions import corrupt
import os
from pathlib import Path



def imagenet_occlusion(img):
    corrupted = corrupt(img, corruption_name = 'defocus_blur', severity=3)

    return corrupted

def finger_blur(img):

    h, w, _ = img.shape

    # random circle location and size
    cx = random.randint(0, w)
    cy = random.randint(0, h)
    r = random.randint(min(h,w)//6, min(h,w)//2)

    # mask
    mask = np.zeros((h,w), dtype=np.uint8)
    cv2.circle(mask, (cx,cy), r, 255, -1)

    # blur image
    blurred = cv2.GaussianBlur(img,(41,41),0)

    # darken finger area
    dark = (blurred * 0.5).astype(np.uint8)

    img_occ = img.copy()
    img_occ[mask==255] = dark[mask==255]

    return img_occ

def sunlight_glare(img):

    h, w, _ = img.shape

    # random glare center
    cx = random.randint(0,w)
    cy = random.randint(0,h)

    # create radial gradient
    Y, X = np.ogrid[:h,:w]
    dist = np.sqrt((X-cx)**2 + (Y-cy)**2)

    radius = random.randint(min(h,w)//5, min(h,w)//2)
    glare = np.clip(1 - dist/radius, 0, 1)

    glare = np.expand_dims(glare, axis=2)

    # brighten image
    glare_img = img.astype(float) + glare*255
    glare_img = np.clip(glare_img,0,255).astype(np.uint8)

    return glare_img

def random_occlusion(img, max_occ=3):
    h, w, _ = img.shape
    img_occ = img.copy()

    num_occ = random.randint(1, max_occ)

    for _ in range(num_occ):
        occ_w = random.randint(w//8, w//3)
        occ_h = random.randint(h//8, h//3)

        x = random.randint(0, w-occ_w)
        y = random.randint(0, h-occ_h)

        color = (0,0,0)  # black occlusion
        cv2.rectangle(img_occ, (x,y), (x+occ_w,y+occ_h), color, -1)

    return img_occ

def edge_occlusion(img):
    h, w, _ = img.shape
    img_occ = img.copy()

    side = random.choice(["left","right","top","bottom"])

    if side == "left":
        width = random.randint(w//6, w//2)
        img_occ[:, :width] = 0

    elif side == "right":
        width = random.randint(w//6, w//2)
        img_occ[:, w-width:] = 0

    elif side == "top":
        height = random.randint(h//6, h//2)
        img_occ[:height, :] = 0

    elif side == "bottom":
        height = random.randint(h//6, h//2)
        img_occ[h-height:, :] = 0

    return img_occ

def dirt_occlusion(img, spots=20):
    h, w, _ = img.shape
    img_occ = img.copy()

    for _ in range(spots):
        x = random.randint(0,w)
        y = random.randint(0,h)
        r = random.randint(5,40)

        cv2.circle(img_occ,(x,y),r,(0,0,0),-1)

    return img_occ


# REQUIRED: dataset root must be explicitly set
DATA_ROOT = os.environ.get("KITTI360_DATASET")

if DATA_ROOT is None:
    raise ValueError(
        "Please set KITTI360_DATASET to your KITTI-360 dataset path"
    )

input_dir = Path(DATA_ROOT) / \
    "data_2d_raw/2013_05_28_drive_0000_sync/image_00/data_rect"

output_dir = Path("augmented_output")
output_dir.mkdir(parents=True, exist_ok=True)

# ====== AUGMENTATION POOL ======
augmentations = [
    ("random_block", random_occlusion),
    ("edge", edge_occlusion),
    ("dirt", dirt_occlusion),
    ("imagenet", imagenet_occlusion),
    ("finger", finger_blur),
    ("glare", sunlight_glare),
]

# ====== LOOP ======
image_paths = sorted(input_dir.glob("*.png"))

print(f"Found {len(image_paths)} images")

for img_path in image_paths:
    img = cv2.imread(str(img_path))

    if img is None:
        print(f"Skipping unreadable: {img_path}")
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # pick ONE random augmentation
    aug_name, aug_func = random.choice(augmentations)
    aug_img = aug_func(img)

    # convert back to BGR for saving
    aug_img_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)

    # optional: include augmentation name in filename
    save_name = f"{img_path.stem}_{aug_name}.png"
    save_path = output_dir / save_name

    cv2.imwrite(str(save_path), aug_img_bgr)

print("Done.")

# plt.figure(figsize=(16,8))

# plt.subplot(2,4,1)
# plt.imshow(img)
# plt.title("Original")

# plt.subplot(2,4,2)
# plt.imshow(occ1)
# plt.title("Random Block")

# plt.subplot(2,4,3)
# plt.imshow(occ2)
# plt.title("Lens Block")

# plt.subplot(2,4,4)
# plt.imshow(occ3)
# plt.title("Debris")

# plt.subplot(2,4,5)
# plt.imshow(occ4)
# plt.title("Imagenet Occlusion")

# plt.subplot(2,4,6)
# plt.imshow(occ5)
# plt.title("Finger Blur")

# plt.subplot(2,4,7)
# plt.imshow(occ6)
# plt.title("Sunlight Glare")

# for i in range(1,8):
#     plt.subplot(2,4,i).axis("off")

# plt.show()

