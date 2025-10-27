#!/usr/bin/env python3
# Phase 1: Gradio + Niivue TotalSegmentator (heart / heartchambers / coronary_arteries / abdominalorgans)

import os, io, base64, json, shutil, tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import nibabel as nib
import gradio as gr
from totalsegmentator.python_api import totalsegmentator


# ----------------------------- Small helpers -----------------------------

def guess_case_id(p: Path) -> str:
    name = p.name
    if name.endswith(".nii.gz"):
        name = name[:-7]
    return name.replace("_0000", "")

def load_nii(p: Path) -> nib.Nifti1Image:
    return nib.load(str(p))

def save_nii(img: nib.Nifti1Image, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(p))

def nii_to_base64_url(p: Path) -> str:
    """Return a data: URL with base64 for .nii.gz so Niivue can fetch it without a separate HTTP server."""
    with open(p, "rb") as f:
        b = f.read()
    b64 = base64.b64encode(b).decode("ascii")
    # gzipped NIfTI default MIME is application/gzip; Niivue accepts the URL as a fetchable resource
    return f"data:application/gzip;base64,{b64}"

def norm_slice(img: np.ndarray) -> np.ndarray:
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip((img - p1) / max(1e-6, (p99 - p1)), 0, 1)
    return (img * 255).astype(np.uint8)

def anatomy_to_task(user_text: str) -> str:
    s = (user_text or "").lower()
    if any(k in s for k in ["coronary", "artery", "arteries", "lad", "rca", "lca"]):
        return "coronary_arteries"
    if any(k in s for k in ["chamber", "atria", "ventricle", "myocard"]):
        return "heartchambers"
    if "abdomen" in s or "abdominal" in s:
        return "abdominalorgans"
    if "heart" in s:
        return "heart"
    # default fallback
    return "heart"


# ----------------------------- Post-processing -----------------------------

HEARTCHAMBER_LABELS = {
    "aorta.nii.gz": 1,
    "heart_atrium_left.nii.gz": 2,
    "heart_atrium_right.nii.gz": 3,
    "heart_myocardium.nii.gz": 4,
    "heart_ventricle_left.nii.gz": 5,
    "heart_ventricle_right.nii.gz": 6,
    "pulmonary_artery.nii.gz": 7,
}

def merge_heartchambers(seg_dir: Path, out_path: Path) -> Optional[Path]:
    combined = None
    ref_aff, ref_hdr = None, None
    for fname, label in HEARTCHAMBER_LABELS.items():
        p = seg_dir / fname
        if not p.exists():
            continue
        nii = load_nii(p)
        data = nii.get_fdata()
        mask = (data > 0).astype(np.uint8) * label
        if combined is None:
            combined = mask
            ref_aff, ref_hdr = nii.affine, nii.header
        else:
            combined[mask > 0] = mask[mask > 0]
    if combined is None:
        return None
    save_nii(nib.Nifti1Image(combined.astype(np.uint8), ref_aff, ref_hdr), out_path)
    return out_path

def pick_output_for_task(task: str, seg_dir: Path, tmp_out_file: Path) -> Path:
    """
    Decide which file to deliver (and create a single label if needed).
    - coronary_arteries: use coronary_arteries.nii.gz
    - heartchambers: merge parts into one multi-label .nii.gz
    - heart: prefer heart.nii.gz if present; else segmentations.nii.gz; else single file
    - abdominalorgans: prefer segmentations.nii.gz; else single file; else naive merge (enumerate)
    """
    task = task.lower()

    if task == "coronary_arteries":
        src = seg_dir / "coronary_arteries.nii.gz"
        if not src.exists():
            raise FileNotFoundError("Expected coronary_arteries.nii.gz not found.")
        shutil.copy(str(src), str(tmp_out_file))
        return tmp_out_file

    if task == "heartchambers":
        out = merge_heartchambers(seg_dir, tmp_out_file)
        if out is None:
            raise RuntimeError("No heart chamber parts found to merge.")
        return tmp_out_file

    if task == "heart":
        # Many TS versions drop a single "heart.nii.gz"; if not, try segmentations, else the only file
        for candidate in ["heart.nii.gz", "segmentations.nii.gz"]:
            p = seg_dir / candidate
            if p.exists():
                shutil.copy(str(p), str(tmp_out_file))
                return tmp_out_file
        cand = list(seg_dir.glob("*.nii.gz"))
        if len(cand) == 1:
            shutil.copy(str(cand[0]), str(tmp_out_file))
            return tmp_out_file
        # naive merge: union → label=1
        ref = load_nii(cand[0])
        combined = np.zeros(ref.shape, dtype=np.uint8)
        for p in cand:
            d = load_nii(p).get_fdata()
            combined[d > 0] = 1
        save_nii(nib.Nifti1Image(combined, ref.affine, ref.header), tmp_out_file)
        return tmp_out_file

    if task == "abdominalorgans":
        # Prefer monolithic file if present
        p = seg_dir / "segmentations.nii.gz"
        if p.exists():
            shutil.copy(str(p), str(tmp_out_file))
            return tmp_out_file
        # If only one file, use it
        cand = list(seg_dir.glob("*.nii.gz"))
        if len(cand) == 1:
            shutil.copy(str(cand[0]), str(tmp_out_file))
            return tmp_out_file
        # Else, multi-label enumerate each file in folder
        ref = load_nii(cand[0])
        combined = np.zeros(ref.shape, dtype=np.uint16)
        label_val = 1
        for pth in cand:
            if pth.name == "segmentations.nii.gz":
                continue
            d = load_nii(pth).get_fdata()
            combined[d > 0] = label_val
            label_val += 1
        save_nii(nib.Nifti1Image(combined, ref.affine, ref.header), tmp_out_file)
        return tmp_out_file

    # Fallback: segmentations.nii.gz or single file
    seg = seg_dir / "segmentations.nii.gz"
    if seg.exists():
        shutil.copy(str(seg), str(tmp_out_file))
        return tmp_out_file
    cand = list(seg_dir.glob("*.nii.gz"))
    if len(cand) == 1:
        shutil.copy(str(cand[0]), str(tmp_out_file))
        return tmp_out_file
    raise FileNotFoundError("Could not determine output file.")


# ----------------------------- Pipeline core -----------------------------

def run_totalseg(in_file: Path, user_request: str, out_dir: Path) -> Tuple[Path, Path, Dict]:
    """
    Runs TotalSegmentator on one file based on user anatomy request.
    Returns: (final_label_path, preview_png_path, report_dict)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    case_id = guess_case_id(in_file)
    work = out_dir / f"{case_id}_work"
    seg_dir = work / "segmentations"
    work.mkdir(parents=True, exist_ok=True)

    task = anatomy_to_task(user_request)

    # 1) segment
    totalsegmentator(
        input=str(in_file),
        output=str(seg_dir),
        task=task,
        verbose=True,
        fast=False,
        ml=False
    )

    # 2) post-process to one label nifti
    tmp_label = work / f"{case_id}_label_tmp.nii.gz"
    final_label = pick_output_for_task(task, seg_dir, tmp_label)

    # 3) export with nnUNet name
    out_label = out_dir / f"{case_id}.nii.gz"
    shutil.move(str(final_label), str(out_label))

    # 4) quick overlay preview with Niivue (data URLs in HTML)
    preview_png = out_dir / f"{case_id}_preview.png"
    # make a simple mid-axial bitmap for quick thumbnail
    base = load_nii(in_file).get_fdata()
    lab = load_nii(out_label).get_fdata()
    mid = base.shape[2] // 2
    from PIL import Image
    bg = norm_slice(base[:, :, mid])
    rgb = np.stack([bg, bg, bg], -1)
    red = rgb[..., 0]
    red[lab[:, :, mid] > 0] = 255
    Image.fromarray(rgb).resize((rgb.shape[1]*2, rgb.shape[0]*2)).save(preview_png)

    # 5) cleanup
    shutil.rmtree(work, ignore_errors=True)

    report = {
        "case_id": case_id,
        "task": task,
        "outputs": {"label": str(out_label), "preview": str(preview_png)}
    }
    return out_label, preview_png, report


# ----------------------------- Niivue HTML -----------------------------

NIVUE_HTML_TEMPLATE = """
<link rel="preconnect" href="https://unpkg.com">
<script src="https://unpkg.com/niivue@latest/dist/niivue.umd.js"></script>
<div style="display:flex;gap:12px;align-items:center;margin:8px 0;">
  <button id="ax" style="padding:6px 10px;">Axial</button>
  <button id="cor" style="padding:6px 10px;">Coronal</button>
  <button id="sag" style="padding:6px 10px;">Sagittal</button>
  <span style="opacity:.7">Scroll to browse slices. Right-click: context menu.</span>
</div>
<canvas id="gl" height="600" style="width:100%;max-height:70vh;border-radius:10px;border:1px solid #ddd;"></canvas>
<script>
(async () => {
  const nii = window.niivue;
  const nv = new nii.Niivue({ logging:false, textHeight:0.02 });
  await nv.attachTo('gl');
  // base image (volume 0)
  await nv.addVolume({ url: "{{BASE_URL}}" });
  // overlay mask (volume 1)
  await nv.addVolume({ url: "{{MASK_URL}}", colormap: "red", opacity: 0.6 });

  // Orientation buttons
  document.getElementById('ax').onclick = () => nv.setSliceType(nv.sliceTypeAxial);
  document.getElementById('cor').onclick = () => nv.setSliceType(nv.sliceTypeCoronal);
  document.getElementById('sag').onclick = () => nv.setSliceType(nv.sliceTypeSagittal);
})();
</script>
"""

def build_niivue_html(nifti_img_path: Path, nifti_mask_path: Path) -> str:
    base_url = nii_to_base64_url(nifti_img_path)
    mask_url = nii_to_base64_url(nifti_mask_path)
    return NIVUE_HTML_TEMPLATE.replace("{{BASE_URL}}", base_url).replace("{{MASK_URL}}", mask_url)


# ----------------------------- Gradio App -----------------------------

def do_segment(file_obj, anatomy_text, output_dir):
    if file_obj is None:
        return None, None, "Please upload a NIfTI file.", ""

    # ✅ Temp only for input copy, not outputs
    tmp = Path(tempfile.mkdtemp(prefix="ts_p1_"))
    in_path = tmp / Path(file_obj.name).name
    shutil.copy(file_obj.name, in_path)

    # ✅ Save outputs in requested folder or ./outputs/
    if output_dir and output_dir.strip():
        out_dir = Path(output_dir)
    else:
        out_dir = Path("./outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        label_path, preview_png, report = run_totalseg(in_path, anatomy_text, out_dir)
        viewer_html = build_niivue_html(in_path, label_path)
        return str(label_path), str(preview_png), json.dumps(report, indent=2), viewer_html

    except Exception as e:
        return None, None, f"❌ Error: {e}", ""

    finally:
        # ✅ Only clean temp input staging, not outputs
        shutil.rmtree(tmp, ignore_errors=True)




with gr.Blocks(title="TotalSegmentator — Phase 1") as demo:
    gr.Markdown("## 🫀 TotalSegmentator (Phase-1) — Heart / Heart Chambers / Coronary Arteries / Abdominal Organs")
    with gr.Row():
        f = gr.File(label="Upload NIfTI (.nii.gz, ideally *_0000.nii.gz)", file_types=[".gz"], file_count="single")
    with gr.Row():
        anatomy = gr.Textbox(label="What do you want to segment?", value="coronary arteries",
                             placeholder="e.g., heart / heart chambers / coronary arteries / abdomen")
        outdir = gr.Textbox(label="Output folder (optional)", value="", placeholder="If blank, uses a temp folder")
    run = gr.Button("Run TotalSegmentator")
    with gr.Row():
        label_out = gr.File(label="Segmented Label (NIfTI)")
        preview = gr.Image(label="Quick Preview (Axial midslice)", interactive=False)
    with gr.Row():
        report = gr.Textbox(label="Report", lines=10)
    viewer = gr.HTML(label="Niivue Viewer")

    run.click(fn=do_segment, inputs=[f, anatomy, outdir], outputs=[label_out, preview, report, viewer])

if __name__ == "__main__":
    demo.launch()
