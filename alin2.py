import streamlit as st
import numpy as np
from PIL import Image

# =========================================================
# BASIC SETUP
# =========================================================
st.set_page_config(page_title="Matrix Image Processing", page_icon="🖼️")
st.title("🖼️ Matrix-Based Image Processing")
st.write("Semua transformasi dan filter dibuat manual menggunakan matriks & konvolusi.")

# =========================================================
# HELPER
# =========================================================
def load_image(uploaded):
    return Image.open(uploaded).convert("RGB")

def apply_affine(img, M):
    A = np.array([
        [M[0,0], M[0,1], M[0,2]],
        [M[1,0], M[1,1], M[1,2]],
        [0,      0,      1     ]
    ])
    inv = np.linalg.inv(A)
    data = inv[:2].reshape(-1)
    return img.transform(img.size, Image.AFFINE, data, resample=Image.BICUBIC)

# =========================================================
# MATRIX OPERATIONS
# =========================================================
def translation(tx, ty):
    return np.array([[1,0,tx],[0,1,ty]])

def scaling(sx, sy, cx, cy):
    return np.array([
        [sx, 0,  cx*(1-sx)],
        [0,  sy, cy*(1-sy)]
    ])

def rotation(angle, cx, cy):
    rad = np.radians(angle)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([
        [c,-s,cx-c*cx+s*cy],
        [s, c,cy-s*cx-c*cy]
    ])

def shear(shx, shy):
    return np.array([[1,shx,0],[shy,1,0]])

def reflection(axis, w, h):
    if axis == "x":
        return np.array([[1,0,0],[0,-1,h]])
    if axis == "y":
        return np.array([[-1,0,w],[0,1,0]])
    return np.array([[-1,0,w],[0,-1,h]])

# =========================================================
# CONVOLUTION
# =========================================================
def convolve_channel(img, kernel):
    k = np.flipud(np.fliplr(kernel))
    h, w = img.shape
    pad = kernel.shape[0]//2
    padded = np.pad(img, pad)
    out = np.zeros((h,w))

    for i in range(h):
        for j in range(w):
            region = padded[i:i+kernel.shape[0], j:j+kernel.shape[1]]
            out[i,j] = np.sum(region * k)
    return np.clip(out, 0, 255)

def blur(img, size):
    kernel = np.ones((size,size))/(size*size)
    arr = np.array(img)
    out = np.zeros_like(arr)
    for c in range(3):
        out[:,:,c] = convolve_channel(arr[:,:,c], kernel)
    return Image.fromarray(out.astype(np.uint8))

def sharpen(img):
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    arr = np.array(img)
    out = np.zeros_like(arr)
    for c in range(3):
        out[:,:,c] = convolve_channel(arr[:,:,c], kernel)
    return Image.fromarray(out.astype(np.uint8))

# =========================================================
# UI
# =========================================================
uploaded = st.file_uploader("Upload image", ["jpg","jpeg","png"])
if uploaded is None:
    st.stop()

img = load_image(uploaded)
st.image(img, caption="Original", use_container_width=True)

op = st.selectbox("Operation", [
    "Translation","Scaling","Rotation","Shearing","Reflection","Blur","Sharpen"
])

if op == "Translation":
    tx = st.slider("Tx",-300,300,50)
    ty = st.slider("Ty",-300,300,50)
    out = apply_affine(img, translation(tx,ty))

elif op == "Scaling":
    sx = st.slider("Scale X",0.1,3.0,1.5)
    sy = st.slider("Scale Y",0.1,3.0,1.5)
    cx, cy = img.width/2, img.height/2
    out = apply_affine(img, scaling(sx,sy,cx,cy))

elif op == "Rotation":
    angle = st.slider("Angle",-180,180,45)
    cx, cy = img.width/2, img.height/2
    out = apply_affine(img, rotation(angle,cx,cy))

elif op == "Shearing":
    shx = st.slider("Shear X",-1.0,1.0,0.4)
    shy = st.slider("Shear Y",-1.0,1.0,0.0)
    out = apply_affine(img, shear(shx,shy))

elif op == "Reflection":
    axis = st.selectbox("Axis",["x","y","xy"])
    out = apply_affine(img, reflection(axis,img.width,img.height))

elif op == "Blur":
    k = st.selectbox("Kernel size",[3,5,7])
    out = blur(img, k)

elif op == "Sharpen":
    out = sharpen(img)

st.image(out, caption=f"Result: {op}", use_container_width=True)
