#!/usr/bin/env python3
# Phase 2.6: Multi-Agent TotalSegmentator (No Niivue) + Compact Pro UI
# NEW: General-purpose auto-merge agent for ANY multi-file task (multi-label 1..N)
# File naming: <case_id>_<task>.nii.gz  (per your "Filename: B" choice)
# Returns previews AND downloads in one pass.

import os, json, shutil, tempfile, re
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import nibabel as nib
import gradio as gr
from PIL import Image, ImageDraw

# ------------------- TotalSegmentator -------------------
from totalsegmentator.python_api import totalsegmentator
try:
    from totalsegmentator.python_api import list_tasks as ts_list_tasks
except Exception:
    ts_list_tasks = None


# =========================== Helpers ===========================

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

def tasks_available() -> set:
    if ts_list_tasks is not None:
        try:
            return set(ts_list_tasks())
        except Exception:
            pass
    # Fallback to a broad set, including your MSK task
    return {
        "heart", "heartchambers", "heartchambers_highres",
        "coronary_arteries", "coronary_arteries_highres", "coronaryarteries",
        "abdominalorgans", "total", "total_mr",
        "thigh_shoulder_muscles_mr", "thigh_shoulder_muscle", "liver", "liver_vessels"
    }

def to_uint8_norm(slice2d: np.ndarray) -> np.ndarray:
    p1, p99 = np.percentile(slice2d, 1), np.percentile(slice2d, 99)
    if p99 <= p1:
        mn, mx = float(np.min(slice2d)), float(np.max(slice2d))
        p1, p99 = (mn, mx if mx > mn else mn + 1.0)
    sl = np.clip((slice2d - p1) / max(1e-6, (p99 - p1)), 0, 1)
    return (sl * 255).astype(np.uint8)

def overlay_slice(base2d: np.ndarray, mask2d: np.ndarray) -> Image.Image:
    gray = to_uint8_norm(base2d)
    rgb = np.stack([gray, gray, gray], axis=-1)
    rgb[..., 0][mask2d > 0] = 255
    return Image.fromarray(rgb)

def pick_slices(n_slices: int, count: int = 4) -> List[int]:
    pos = [0.25, 0.50, 0.75, 0.90][:count]
    idx = [min(max(int(p * (n_slices - 1)), 0), n_slices - 1) for p in pos]
    out = []
    for i in idx:
        if i not in out:
            out.append(i)
    while len(out) < count and out[-1] + 1 < n_slices:
        out.append(out[-1] + 1)
    return out[:count]

def make_overlay_png(img_path: Path, mask_path: Path, out_png: Path, axis: int = 2, scale: float = 0.5) -> Path:
    img = load_nii(img_path).get_fdata()
    msk = load_nii(mask_path).get_fdata()
    k = img.shape[axis] // 2
    if axis == 0:
        base, lab = img[k, :, :], msk[k, :, :]
    elif axis == 1:
        base, lab = img[:, k, :], msk[:, k, :]
    else:
        base, lab = img[:, :, k], msk[:, :, k]
    im = overlay_slice(base, lab)
    new_w, new_h = max(1, int(im.width * scale)), max(1, int(im.height * scale))
    im.resize((new_w, new_h), Image.LANCZOS).save(out_png)
    return out_png

def make_overlay_grid_png(img_path: Path, mask_path: Path, out_png: Path, axis: int = 2, tiles: int = 4, scale: float = 0.7) -> Path:
    img = load_nii(img_path).get_fdata()
    msk = load_nii(mask_path).get_fdata()
    n = img.shape[axis]
    idxs = pick_slices(n, 4)

    panels = []
    for k in idxs:
        if axis == 0:
            base, lab = img[k, :, :], msk[k, :, :]
        elif axis == 1:
            base, lab = img[:, k, :], msk[:, k, :]
        else:
            base, lab = img[:, :, k], msk[:, :, k]
        im = overlay_slice(base, lab)
        new_w, new_h = max(1, int(im.width * scale)), max(1, int(im.height * scale))
        im = im.resize((new_w, new_h), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        box_w = 140
        draw.rectangle([6, 6, box_w, 34], outline=(255,255,255), width=2)
        draw.text((12, 10), f"Slice {k}/{n-1}", fill=(255,255,255))
        panels.append(im)

    w, h = panels[0].size
    grid = Image.new("RGB", (w*2, h*2), (12,12,12))
    for i, im in enumerate(panels):
        x = (i % 2) * w
        y = (i // 2) * h
        grid.paste(im, (x, y))
    grid.save(out_png)
    return out_png

def make_overlay_gif(img_path: Path, mask_path: Path, out_gif: Path, axis: int = 2, step: int = 2, duration_ms: int = 300) -> Path:
    # duration_ms=300 => slower GIF per your last preference
    img = load_nii(img_path).get_fdata()
    msk = load_nii(mask_path).get_fdata()
    frames = []
    for k in range(0, img.shape[axis], step):
        if axis == 0:
            base, lab = img[k, :, :], msk[k, :, :]
        elif axis == 1:
            base, lab = img[:, k, :], msk[:, k, :]
        else:
            base, lab = img[:, :, k], msk[:, :, k]
        im = overlay_slice(base, lab)
        new_w, new_h = max(1, int(im.width * 0.6)), max(1, int(im.height * 0.6))
        frames.append(im.resize((new_w, new_h), Image.LANCZOS))
    if not frames:
        raise RuntimeError("No frames for GIF.")
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    return out_gif

def safe_task_suffix(task: str) -> str:
    # normalize task for filename: keep alnum, underscore; convert others to underscore
    s = re.sub(r"[^0-9A-Za-z_]+", "_", task.strip().lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "task"


# =========================== Agents ===========================

class RouterAgent:
    MAP = {
        "Cardiovascular ▸ Heart Chambers (NCCT/CTCA)": [
            "heartchambers_highres", "heartchambers"
        ],
        "Cardiovascular ▸ Coronary Arteries (NCCT/CTCA)": [
            "coronary_arteries", "coronary_arteries_highres", "coronaryarteries"
        ],
        "Abdominal ▸ Abdomen (CT)": [
            "abdominalorgans"
        ],
        "Thighs ▸ Thigh Muscles (MR)": [
            "thigh_shoulder_muscles_mr", "thigh_shoulder_muscle"
        ],
        # You can add e.g. "Liver ▸ Liver" : ["liver", "liver_vessels"] later; merge agent will handle multi-files automatically
    }
    def __init__(self):
        self._avail = tasks_available()

    def route(self, selection: str) -> str:
        if selection not in self.MAP:
            raise ValueError(f"Unknown selection: {selection}")
        for cand in self.MAP[selection]:
            if cand in self._avail:
                return cand
        return self.MAP[selection][0]

class SegmentationAgent:
    def __init__(self, device: str = "auto"):
        self.device = device

    def _prepare_device_env(self):
        if self.device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            os.environ["TOTALSEG_FORCE_CPU"] = "1"
        elif self.device == "cuda":
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            os.environ.pop("TOTALSEG_FORCE_CPU", None)

    def run(self, in_file: Path, task: str, seg_out_dir: Path,
            fast: bool=False, ml: bool=False, verbose: bool=True):
        seg_out_dir.mkdir(parents=True, exist_ok=True)
        self._prepare_device_env()
        try:
            totalsegmentator(
                input=str(in_file),
                output=str(seg_out_dir),
                task=task,
                verbose=verbose,
                fast=fast,
                ml=ml,
                device=(None if self.device == "auto" else self.device)
            )
        except TypeError:
            totalsegmentator(
                input=str(in_file),
                output=str(seg_out_dir),
                task=task,
                verbose=verbose,
                fast=fast,
                ml=ml
            )

class PostprocessAgent:
    """
    Post-processing with robust AUTO-MERGE:
    - If exactly one .nii.gz → return it.
    - If "segmentations.nii.gz" exists → return it.
    - If multiple .nii.gz → build multi-label (1..N) in a stable filename-sorted order.
    - Keeps a label_map {stem: label_id} for QC report.
    - Special-cases allowed (e.g., heartchambers merged with fixed map) but not required anymore.
    """
    HEARTCHAMBER_LABELS = {
        "aorta.nii.gz": 1,
        "heart_atrium_left.nii.gz": 2,
        "heart_atrium_right.nii.gz": 3,
        "heart_myocardium.nii.gz": 4,
        "heart_ventricle_left.nii.gz": 5,
        "heart_ventricle_right.nii.gz": 6,
        "pulmonary_artery.nii.gz": 7,
    }

    def _merge_labeled(self, seg_dir: Path, out_path: Path, files: List[Path]) -> Dict[str, int]:
        # Multi-file generic merge: label 1..N in sorted order by basename
        files_sorted = sorted(files, key=lambda p: p.name.lower())
        ref = load_nii(files_sorted[0])
        combined = np.zeros(ref.shape, dtype=np.uint16)
        label_map: Dict[str, int] = {}
        label_val = 1
        for pth in files_sorted:
            d = load_nii(pth).get_fdata()
            combined[d > 0] = label_val
            label_map[pth.name.replace(".nii.gz", "")] = label_val
            label_val += 1
        save_nii(nib.Nifti1Image(combined, ref.affine, ref.header), out_path)
        return label_map

    def _merge_heartchambers_strict(self, seg_dir: Path, out_path: Path) -> Optional[Dict[str, int]]:
        combined = None
        ref_aff, ref_hdr = None, None
        label_map: Dict[str, int] = {}
        for fname, label in self.HEARTCHAMBER_LABELS.items():
            p = seg_dir / fname
            if not p.exists():
                continue
            nii = load_nii(p)
            data = nii.get_fdata()
            mask = (data > 0).astype(np.uint8) * label
            label_map[fname.replace(".nii.gz", "")] = label
            if combined is None:
                combined = mask
                ref_aff, ref_hdr = nii.affine, nii.header
            else:
                combined[mask > 0] = mask[mask > 0]
        if combined is None:
            return None
        save_nii(nib.Nifti1Image(combined.astype(np.uint8), ref_aff, ref_hdr), out_path)
        return label_map

    def pick_output(self, task: str, seg_dir: Path, tmp_out_file: Path) -> Tuple[Path, Dict[str, int]]:
        t = task.lower()

        # 1) direct single-file known cases (e.g., coronary)
        if t.startswith("coronary_arteries") or t == "coronaryarteries":
            src = seg_dir / "coronary_arteries.nii.gz"
            if not src.exists():
                alt = seg_dir / "coronaryarteries.nii.gz"
                src = alt if alt.exists() else src
            if not src.exists():
                # fall back to generic logic
                pass
            else:
                shutil.copy(str(src), str(tmp_out_file))
                return tmp_out_file, {"coronary_arteries": 1}

        # 2) prefer pre-merged if present
        mono = seg_dir / "segmentations.nii.gz"
        if mono.exists():
            shutil.copy(str(mono), str(tmp_out_file))
            # Try to infer a label map from directory listing (best-effort)
            parts = [p for p in seg_dir.glob("*.nii.gz") if p.name != "segmentations.nii.gz"]
            label_map = {}
            if parts:
                # Not strictly accurate without per-voxel mapping; just enumerate names as meta
                for i, p in enumerate(sorted(parts, key=lambda q: q.name.lower()), start=1):
                    label_map[p.name.replace(".nii.gz", "")] = i
            return tmp_out_file, label_map

        # 3) task-specific strict merge for heartchambers (preserve fixed labels)
        if t.startswith("heartchambers"):
            lm = self._merge_heartchambers_strict(seg_dir, tmp_out_file)
            if lm is not None:
                return tmp_out_file, lm
            # if not found, fall through to auto-merge

        # 4) AUTO-MERGE for ANY multi-file output
        cand = [p for p in seg_dir.glob("*.nii.gz")]
        if len(cand) == 0:
            raise FileNotFoundError("No NIfTI files found in segmentation output.")
        if len(cand) == 1:
            shutil.copy(str(cand[0]), str(tmp_out_file))
            stem = cand[0].name.replace(".nii.gz", "")
            return tmp_out_file, {stem: 1}

        # Multi-file: generic multi-label merge (1..N)
        # Filter out "segmentations.nii.gz" if present (already handled above), and ignore obvious non-structures if any
        cand = [p for p in cand if p.name != "segmentations.nii.gz"]
        label_map = self._merge_labeled(seg_dir, tmp_out_file, cand)
        return tmp_out_file, label_map

class QCAgent:
    def summarize(self, img_path: Path, label_path: Path, task: str, label_map: Dict[str, int]) -> Dict:
        lab = load_nii(label_path).get_fdata()
        uniq, counts = np.unique(lab, return_counts=True)
        summary = {
            "task": task,
            "unique_labels": [int(x) for x in uniq.tolist()],
            "counts": [int(x) for x in counts.tolist()],
            "voxels_nonzero": int((lab > 0).sum()),
            "label_map": label_map or {}
        }
        if task.startswith("coronary_arteries") or task == "coronaryarteries":
            summary["coronary_mask_binary"] = set(uniq.tolist()) <= {0.0, 1.0}
        return summary


# =========================== Orchestrator ===========================

class OrchestratorAgent:
    def __init__(self, device: str = "auto"):
        self.router = RouterAgent()
        self.seg = SegmentationAgent(device=device)
        self.post = PostprocessAgent()
        self.qc = QCAgent()

    def run(self, in_file: Path, selection: str, outputs_dir: Path) -> Tuple[Path, Path, Path, Path, Dict]:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        case_id = guess_case_id(in_file)
        work = outputs_dir / f"{case_id}_work"
        seg_dir = work / "segmentations"
        work.mkdir(parents=True, exist_ok=True)

        task = self.router.route(selection)
        self.seg.run(in_file, task, seg_dir, fast=False, ml=False, verbose=True)

        # Choose output and get label_map (for multi-file merges)
        tmp_label = work / f"{case_id}_label_tmp.nii.gz"
        final_label_tmp, label_map = self.post.pick_output(task, seg_dir, tmp_label)

        # Filename style: <case_id>_<task>.nii.gz
        task_suffix = safe_task_suffix(task)
        final_label = outputs_dir / f"{case_id}_{task_suffix}.nii.gz"
        shutil.move(str(final_label_tmp), str(final_label))

        # Visuals
        mid_png  = outputs_dir / f"{case_id}_{task_suffix}_overlay_mid.png"
        grid_png = outputs_dir / f"{case_id}_{task_suffix}_overlay_4slices.png"
        anim_gif = outputs_dir / f"{case_id}_{task_suffix}_overlay_scroll.gif"
        make_overlay_png(in_file, final_label, mid_png,  axis=2, scale=0.5)
        make_overlay_grid_png(in_file, final_label, grid_png, axis=2, tiles=4, scale=0.7)
        make_overlay_gif(in_file, final_label, anim_gif, axis=2, step=2, duration_ms=300)  # slower GIF

        qc = self.qc.summarize(in_file, final_label, task, label_map)
        shutil.rmtree(work, ignore_errors=True)

        report = {
            "case_id": case_id,
            "task_chosen": task,
            "device": getattr(self.seg, "device", "auto"),
            "outputs": {
                "label": str(final_label),
                "overlay_mid_png": str(mid_png),
                "overlay_grid_png": str(grid_png),
                "overlay_gif": str(anim_gif),
            },
            "qc": qc,
            "installed_tasks_sample": sorted(list(tasks_available()))[:30]
        }
        return final_label, mid_png, grid_png, anim_gif, report


# =========================== App Logic ===========================

CHOICES = [
    "Cardiovascular ▸ Heart Chambers (NCCT/CTCA)",
    "Cardiovascular ▸ Coronary Arteries (NCCT/CTCA)",
    "Abdominal ▸ Abdomen (CT)",
    "Thighs ▸ Thigh Muscles (MR)",
    # Add "Liver ▸ Liver" later if you want; router + merge agent already support multi-file
]

def do_segment(file_obj, selection, output_dir, device_choice):
    if file_obj is None:
        return (None,)*8 + ("Please upload a NIfTI file.",)

    tmp = Path(tempfile.mkdtemp(prefix="ts_p2_"))
    in_path = tmp / Path(file_obj.name).name
    shutil.copy(file_obj.name, in_path)

    out_dir = Path(output_dir) if (output_dir and output_dir.strip()) else Path("./outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = {"Auto": "auto", "GPU (CUDA)": "cuda", "CPU": "cpu"}[device_choice]

    try:
        orch = OrchestratorAgent(device=device)
        label_path, mid_png, grid_png, anim_gif, report = orch.run(in_path, selection, out_dir)

        # Return to BOTH preview and download components
        return (
            str(label_path),   # label download
            str(mid_png),      # mid preview
            str(grid_png),     # grid preview
            str(anim_gif),     # gif preview
            str(mid_png),      # mid download
            str(grid_png),     # grid download
            str(anim_gif),     # gif download
            json.dumps(report, indent=2)
        )
    except Exception as e:
        return (None, None, None, None, None, None, None, f"❌ Error: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# =========================== UI (Compact Pro) ===========================

CSS = """
.gradio-container { max-width: 1220px !important; margin: 0 auto !important; }
.section { border: 1px solid #e7e7e7; border-radius: 10px; padding: 12px; background: #fcfcfc; }
.section h3 { margin: 0 0 8px 0; font-size: 1.02rem; font-weight: 600; color: #222; }
.viewer { border: 1px solid #14181d; border-radius: 12px; padding: 10px; background: #0f1318; }
.viewer h3 { margin: 0 0 8px 0; font-size: 1.02rem; font-weight: 600; color: #fff; }
img.svelte-1ipelgc { background: #0f1318; }
"""

with gr.Blocks(title="TotalSegmentator — Phase 2.6 (Multi-Agent, Auto-Merge, No Niivue)", css=CSS) as demo:
    with gr.Row(equal_height=True):
        # LEFT: Inputs + Downloads
        with gr.Column(scale=5):
            with gr.Group(elem_classes=["section"]):
                gr.Markdown("### Input")
                f = gr.File(label="Upload NIfTI (.nii.gz, ideally *_0000.nii.gz)", file_types=[".gz"], file_count="single")
                with gr.Row():
                    selection = gr.Dropdown(choices=CHOICES,
                                            value="Cardiovascular ▸ Coronary Arteries (NCCT/CTCA)",
                                            label="Anatomy")
                    device = gr.Radio(choices=["Auto", "GPU (CUDA)", "CPU"], value="Auto", label="Device")
                outdir = gr.Textbox(label="Output folder (optional)", value="", placeholder="Default: ./outputs")
                run = gr.Button("Run TotalSegmentator", variant="primary")

            with gr.Group(elem_classes=["section"]):
                gr.Markdown("### Downloads")
                label_out = gr.File(label="Segmented Label (NIfTI)")
                with gr.Row():
                    dl_mid  = gr.File(label="Mid-slice overlay (PNG)")
                    dl_grid = gr.File(label="4-slice overlay (PNG)")
                    dl_gif  = gr.File(label="Animated overlay (GIF)")

            with gr.Group(elem_classes=["section"]):
                gr.Markdown("### Report (QC + Debug)")
                report = gr.Textbox(lines=12, label="", show_label=False)

        # RIGHT: Previews
        with gr.Column(scale=7):
            with gr.Group(elem_classes=["viewer"]):
                gr.Markdown("### Previews")
                with gr.Row():
                    overlay_mid  = gr.Image(interactive=False, height=320, label="Mid (50%)")
                    overlay_grid = gr.Image(interactive=False, height=320, label="4-slice Grid")
                overlay_gif = gr.Image(interactive=False, height=360, label="Animated GIF (slow)")

    # Single handler populates everything (previews + downloads + report)
    run.click(
        fn=do_segment,
        inputs=[f, selection, outdir, device],
        outputs=[
            label_out,         # download nifti
            overlay_mid,       # preview mid
            overlay_grid,      # preview grid
            overlay_gif,       # preview gif
            dl_mid,            # download mid
            dl_grid,           # download grid
            dl_gif,            # download gif
            report             # report
        ]
    )

if __name__ == "__main__":
    demo.launch()
