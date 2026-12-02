import json
import time
from pathlib import Path

import numpy as np
import torch
import smplx
import viser
import yaml

from egoallo.inference_utils import InferenceInputTransforms, InferenceTrajectoryPaths


# ======================================================================

# ======================================================================
TRAJ_ROOT   = Path("xxx/data/adt-raw/"
                   "Apartment_release_work_skeleton_seq137_M1292")
JSON_PATH   = TRAJ_ROOT / "Skeleton_T.json"
SMPLH_PATH  = Path("../../smplh")
OUTPUT_DIR  = Path("xxx/adt-vrs/Apartment_release_work_skeleton_seq137_M1292")


START_INDEX = 0
TRAJ_LENGTH = None


ROT_X_DEG = 90.0
ROT_Y_DEG = 0.0
ROT_Z_DEG = 0.0

CONTACT_THRESHOLD = 0.05   
SAVE_NPZ  = True
VISUALIZE = True


ENABLE_CPF_ALIGN          = True   
CPF_ALIGN_LOSS_W          = 1.0    
CPF_ALIGN_ITERS           = 80     
CPF_ALIGN_LR              = 0.005  
GLASSES_VERTEX_ID_OVERRIDE = -1    


GLASSES_OFFSET_FROM_HEAD_YUP = (0.0, 0.12, 0.07)


# ======================================================================

# ======================================================================
print("=" * 60)
print("Step 1: Load ADT skeleton data")
print("=" * 60)

with open(JSON_PATH) as f:
    raw = json.load(f)
frames = raw if isinstance(raw, list) else raw.get("frames", list(raw.values())[0])

joints_seq  = np.array([f["joints"]  for f in frames], dtype=np.float32)
markers_seq = np.array([f["markers"] for f in frames], dtype=np.float32)
F_raw = joints_seq.shape[0]
print(f"Loaded {F_raw} frames (originally 120 FPS), with {joints_seq.shape[1]} joints per frame")

timestamps_adt_ns = None
for key in ("timestamp_ns", "timestamp", "time_ns",
            "device_time_ns", "capture_timestamp_ns"):
    if key in frames[0]:
        ts_raw = np.array([f[key] for f in frames], dtype=np.float64)
        timestamps_adt_ns = (ts_raw * 1e9).astype(np.int64) \
                            if ts_raw.max() < 1e10 else ts_raw.astype(np.int64)
        print(f"ADT timestamps read from field '{key}'")
        break

if timestamps_adt_ns is None:
    raise RuntimeError("No timestamp field found in JSON; cannot align with Aria MPS.")

adt_start_ns = timestamps_adt_ns[0]
adt_end_ns   = timestamps_adt_ns[-1]
print(f"ADT timestamp range: {adt_start_ns} ~ {adt_end_ns} ns")


# ======================================================================

# ======================================================================
print("\n" + "=" * 60)
print("Step 2: Load real Aria MPS CPF data")
print("=" * 60)

traj_paths = InferenceTrajectoryPaths.find(TRAJ_ROOT)
transforms = InferenceInputTransforms.load(
    traj_paths.vrs_file,
    traj_paths.slam_root_dir,
    fps=30,
).to(device="cpu")

Ts_world_cpf_all   = transforms.Ts_world_cpf
pose_timestamps_sec = transforms.pose_timesteps
timestamps_aria_ns  = (np.array(pose_timestamps_sec) * 1e9).astype(np.int64)
T_aria_all = len(timestamps_aria_ns)

print(f"Total Aria MPS frames: {T_aria_all} @ ~30 FPS")
print(f"Aria timestamp range: {timestamps_aria_ns[0]} ~ {timestamps_aria_ns[-1]} ns")

valid_mask    = (timestamps_aria_ns >= adt_start_ns) & \
                (timestamps_aria_ns <= adt_end_ns)
valid_indices = np.where(valid_mask)[0]

if len(valid_indices) == 0:
    raise RuntimeError(
        "ADT and Aria time ranges do not overlap!\n"
        f"  ADT : {adt_start_ns} ~ {adt_end_ns} ns\n"
        f"  Aria: {timestamps_aria_ns[0]} ~ {timestamps_aria_ns[-1]} ns"
    )

print(f"Valid Aria frames (within the ADT time range): {len(valid_indices)} frames "
      f"[global indices {valid_indices[0]} ~ {valid_indices[-1]}]")

seg_start = valid_indices[0] + START_INDEX
seg_end   = (valid_indices[0] + START_INDEX + TRAJ_LENGTH) \
            if TRAJ_LENGTH is not None else (valid_indices[-1] + 1)
seg_end   = min(seg_end, valid_indices[-1] + 1)
F         = seg_end - seg_start

aria_ts_slice = timestamps_aria_ns[seg_start:seg_end]
aria_cpf_raw  = Ts_world_cpf_all[seg_start:seg_end]
aria_cpf_np   = aria_cpf_raw.numpy().astype(np.float32) \
                if isinstance(aria_cpf_raw, torch.Tensor) \
                else aria_cpf_raw.astype(np.float32)

assert len(aria_ts_slice) == F == len(aria_cpf_np), "Frame counts do not match"
print(f"Using Aria frame range: [{seg_start}, {seg_end}), {F} frames in total")
del transforms


# ======================================================================

# ======================================================================
print("\n" + "=" * 60)
print("Step 3: Timestamp alignment (ADT 120FPS → Aria 30FPS)")
print("=" * 60)

matched_adt_idx = np.array(
    [np.argmin(np.abs(timestamps_adt_ns - t)) for t in aria_ts_slice],
    dtype=np.int64,
)
dt_ms = np.abs(timestamps_adt_ns[matched_adt_idx] - aria_ts_slice) / 1e6

print(f"Timestamp matching error: mean={dt_ms.mean():.2f} ms  "
      f"max={dt_ms.max():.2f} ms  std={dt_ms.std():.2f} ms")
if dt_ms.max() > 20.0:
    print(f"⚠  Warning: maximum error {dt_ms.max():.1f} ms > 20 ms")
else:
    print("✅ Good timestamp matching quality(< 20 ms)")

joints_seq_aligned  = joints_seq[matched_adt_idx]
markers_seq_aligned = markers_seq[matched_adt_idx]
print(f"Alignment complete: {F} frames")

# ======================================================================

# ======================================================================
ADT_TO_SMPLH = {
    0: 0,   1: 3,   2: 6,   3: 9,   4: 15,
    5: 13,  6: 16,  7: 18,  8: 20,
    24: 14, 25: 17, 26: 19, 27: 21,
    43: 1,  44: 4,  45: 7,  46: 10,
    47: 2,  48: 5,  49: 8,  50: 11,
}
adt_idx   = torch.tensor(list(ADT_TO_SMPLH.keys()),   dtype=torch.long)
smplh_idx = torch.tensor(list(ADT_TO_SMPLH.values()), dtype=torch.long)

# ======================================================================

# ======================================================================
print("\n" + "=" * 60)
print("Step 5: SMPL-H IK fitting")
print("=" * 60)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

smplh_model = smplx.create(
    model_path=str(SMPLH_PATH),
    model_type="smplh",
    gender="neutral",
    use_pca=False,
    num_betas=10,
    batch_size=F,
    ext="npz",
).to(device)

target = torch.from_numpy(joints_seq_aligned).to(device)


global_orient   = torch.zeros(F, 3,  device=device, requires_grad=True)
body_pose       = torch.zeros(F, 63, device=device, requires_grad=True)
left_hand_pose  = torch.zeros(F, 45, device=device, requires_grad=True)
right_hand_pose = torch.zeros(F, 45, device=device, requires_grad=True)
betas           = torch.zeros(1, 10, device=device, requires_grad=True)
transl          = target[:, 0, :].clone().detach().requires_grad_(True)


def run_opt(params, lr, n_iter, fit_hands=False):

    opt = torch.optim.Adam(params, lr=lr)
    for it in range(n_iter):
        opt.zero_grad()
        out = smplh_model(
            global_orient=global_orient, body_pose=body_pose,
            left_hand_pose=left_hand_pose, right_hand_pose=right_hand_pose,
            betas=betas.expand(F, -1), transl=transl,
        )
        pred = out.joints[:, smplh_idx]
        gt   = target[:, adt_idx]
        loss = ((pred - gt) ** 2).mean() + 1e-3 * (body_pose ** 2 ).mean()
        if fit_hands:
            loss = loss + 1e-3 * ((left_hand_pose**2).mean()
                                  + (right_hand_pose**2).mean())
        loss.backward()
        opt.step()
        if it % max(1, n_iter // 5) == 0:
            print(f"    iter {it:4d}  loss = {loss.item():.6f}")


print("Stage 1 / Coarse adjustment of global position and orientation ...")
run_opt([global_orient, transl],                    lr=0.05, n_iter=50)
print("Stage 2 / Refine full-body pose + body shape ...")
run_opt([global_orient, transl, body_pose, betas],  lr=0.02, n_iter=50)
print("Stage 3 / Fit both hands ...")
run_opt([global_orient, transl, body_pose, betas,
         left_hand_pose, right_hand_pose],           lr=0.01, n_iter=50,
        fit_hands=True)


# ======================================================================

# ======================================================================
GLASSES_VERTEX_ID = -1

if ENABLE_CPF_ALIGN:
    print("\n" + "=" * 60)
    print("Step 5.5: [v6] CPF alignment IK")
    print("=" * 60)


    if GLASSES_VERTEX_ID_OVERRIDE >= 0:
        GLASSES_VERTEX_ID = GLASSES_VERTEX_ID_OVERRIDE
        print(f"Using user-specified glasses vertex ID: {GLASSES_VERTEX_ID}")
    else:
        with torch.no_grad():
            # canonical T-pose with current betas
            canonical_out = smplh_model(
                global_orient   = torch.zeros(F, 3, device=device),
                body_pose       = torch.zeros(F, 63, device=device),
                left_hand_pose  = torch.zeros(F, 45, device=device),
                right_hand_pose = torch.zeros(F, 45, device=device),
                betas           = betas.detach().expand(F, -1),
                transl          = torch.zeros(F, 3, device=device),
            )
            canonical_verts  = canonical_out.vertices[0]      # (V, 3) y-up
            canonical_head_j = canonical_out.joints[0, 15]    # head joint


            offset = torch.tensor(GLASSES_OFFSET_FROM_HEAD_YUP,
                                  device=device, dtype=torch.float32)
            glasses_target = canonical_head_j + offset

            dists = ((canonical_verts - glasses_target) ** 2).sum(-1)
            GLASSES_VERTEX_ID = int(dists.argmin().item())

            sel_pos    = canonical_verts[GLASSES_VERTEX_ID].cpu().numpy()
            rel_to_hd  = (canonical_verts[GLASSES_VERTEX_ID]
                          - canonical_head_j).cpu().numpy()
            print(f"Automatically selected glasses vertex ID: {GLASSES_VERTEX_ID}")
            print(f"  Vertex position(canonical y-up): {sel_pos.round(3)}")
            print(f"  Relative to head_joint:        {rel_to_hd.round(3)}")
            print(f"  Distance to target (expected < 3cm):       {float(dists[GLASSES_VERTEX_ID]**0.5):.3f} m")


    aria_cpf_pos_yup = torch.from_numpy(aria_cpf_np[:, 4:7]).to(device).float()  # (F,3) y-up
    with torch.no_grad():
        pre_out = smplh_model(
            global_orient=global_orient, body_pose=body_pose,
            left_hand_pose=left_hand_pose, right_hand_pose=right_hand_pose,
            betas=betas.expand(F, -1), transl=transl,
        )
        pre_glasses = pre_out.vertices[:, GLASSES_VERTEX_ID, :]
        pre_err = torch.norm(pre_glasses - aria_cpf_pos_yup, dim=-1)
        print(f"CPF↔glasses_vertex distance before alignment: "
              f"mean={pre_err.mean()*100:.1f} cm  "
              f"max={pre_err.max()*100:.1f} cm")


    def run_opt_cpf(params, lr, n_iter):
        opt = torch.optim.Adam(params, lr=lr)
        for it in range(n_iter):
            opt.zero_grad()
            out = smplh_model(
                global_orient=global_orient, body_pose=body_pose,
                left_hand_pose=left_hand_pose, right_hand_pose=right_hand_pose,
                betas=betas.expand(F, -1), transl=transl,
            )

            pred = out.joints[:, smplh_idx]
            gt   = target[:, adt_idx]
            adt_loss = ((pred - gt) ** 2).mean()


            glasses_pred = out.vertices[:, GLASSES_VERTEX_ID, :]    # (F, 3) y-up
            cpf_loss = ((glasses_pred - aria_cpf_pos_yup) ** 2).mean()


            pose_reg = 1e-3 * (body_pose ** 2).mean()

            loss = adt_loss + CPF_ALIGN_LOSS_W * cpf_loss + pose_reg
            loss.backward()
            opt.step()

            if it % max(1, n_iter // 5) == 0:
                print(f"    iter {it:4d}  total={loss.item():.6f}  "
                      f"adt={adt_loss.item():.6f}  "
                      f"cpf={cpf_loss.item():.6f}")

    print(f"Stage 4 / CPF alignment(W={CPF_ALIGN_LOSS_W}, "
          f"iters={CPF_ALIGN_ITERS}, lr={CPF_ALIGN_LR})...")

    run_opt_cpf([global_orient, body_pose, transl],
                lr=CPF_ALIGN_LR, n_iter=CPF_ALIGN_ITERS)


    with torch.no_grad():
        post_out = smplh_model(
            global_orient=global_orient, body_pose=body_pose,
            left_hand_pose=left_hand_pose, right_hand_pose=right_hand_pose,
            betas=betas.expand(F, -1), transl=transl,
        )
        post_glasses = post_out.vertices[:, GLASSES_VERTEX_ID, :]
        post_err = torch.norm(post_glasses - aria_cpf_pos_yup, dim=-1)
        print(f"CPF↔glasses_vertex distance after alignment: "
              f"mean={post_err.mean()*100:.2f} cm  "
              f"max={post_err.max()*100:.2f} cm")
        print(f"Improvement: {(pre_err.mean()-post_err.mean())*100:.1f} cm "
              f"(reduction:  {(1-post_err.mean()/pre_err.mean())*100:.1f}%)")
else:
    print("\n[v6] ENABLE_CPF_ALIGN=False,skipping Stage 4.")


# ======================================================================

# ======================================================================
print("\nFinal forward pass: computing mesh vertices for all frames ...")
with torch.no_grad():
    final_out = smplh_model(
        global_orient=global_orient, body_pose=body_pose,
        left_hand_pose=left_hand_pose, right_hand_pose=right_hand_pose,
        betas=betas.expand(F, -1), transl=transl,
    )

vertices_all = final_out.vertices.cpu().numpy()   # (F, V, 3) y-up
joints_world = final_out.joints                   # (F, J, 3) GPU y-up
faces        = smplh_model.faces.astype(np.int32)
print(f"Mesh: {vertices_all.shape[1]} vertices, {faces.shape[0]} faces")


print("\n=== transl vs. actual pelvis position ===")
with torch.no_grad():
    _zero_out = smplh_model(
        global_orient=torch.zeros(F, 3, device=device),
        body_pose=torch.zeros(F, 63, device=device),
        left_hand_pose=torch.zeros(F, 45, device=device),
        right_hand_pose=torch.zeros(F, 45, device=device),
        betas=betas.detach().expand(F, -1),
        transl=torch.zeros(F, 3, device=device),
    )
    template_pelvis = _zero_out.joints[0, 0].cpu().numpy()
print(f"SMPL-H template pelvis offset (y-up, with fitted betas): {template_pelvis}")
print(f"  → The y component of {template_pelvis[1]*100:.1f} cm is the difference between transl and the actual pelvis")

actual_pelvis_yup = final_out.joints[:, 0, :].detach().cpu().numpy()
transl_yup        = transl.detach().cpu().numpy()
diff = actual_pelvis_yup[:, 1] - transl_yup[:, 1]
print(f"Mean actual pelvis y: {actual_pelvis_yup[:, 1].mean():.3f} m")
print(f"Mean transl y: {transl_yup[:, 1].mean():.3f} m")
print(f"Difference (expected ≈ template y offset): {diff.mean():.3f} m  std={diff.std():.4f}")
print(f"betas: {betas.detach().cpu().numpy().flatten()}")


# ======================================================================

# ======================================================================
def axis_angle_to_quaternion(aa: torch.Tensor) -> torch.Tensor:
    angle  = torch.norm(aa, dim=-1, keepdim=True)
    half   = angle * 0.5
    small  = angle < 1e-8
    safe_a = torch.where(small, torch.ones_like(angle), angle)
    factor = torch.where(small, torch.full_like(angle, 0.5),
                         torch.sin(half) / safe_a)
    return torch.cat([torch.cos(half), aa * factor], dim=-1)


def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    m = R
    trace = m[0,0] + m[1,1] + m[2,2]
    if trace > 0:
        s = 2.0 * torch.sqrt(trace + 1.0)
        return torch.stack([(0.25*s), (m[2,1]-m[1,2])/s,
                            (m[0,2]-m[2,0])/s, (m[1,0]-m[0,1])/s])
    elif (m[0,0] > m[1,1]) and (m[0,0] > m[2,2]):
        s = 2.0 * torch.sqrt(1.0 + m[0,0] - m[1,1] - m[2,2])
        return torch.stack([(m[2,1]-m[1,2])/s, (0.25*s),
                            (m[0,1]+m[1,0])/s, (m[0,2]+m[2,0])/s])
    elif m[1,1] > m[2,2]:
        s = 2.0 * torch.sqrt(1.0 + m[1,1] - m[0,0] - m[2,2])
        return torch.stack([(m[0,2]-m[2,0])/s, (m[0,1]+m[1,0])/s,
                            (0.25*s), (m[1,2]+m[2,1])/s])
    else:
        s = 2.0 * torch.sqrt(1.0 + m[2,2] - m[0,0] - m[1,1])
        return torch.stack([(m[1,0]-m[0,1])/s, (m[0,2]+m[2,0])/s,
                            (m[1,2]+m[2,1])/s, (0.25*s)])


def _rx(deg, dev, dt):
    a = torch.tensor(deg * np.pi / 180.0, device=dev, dtype=dt)
    c, s = torch.cos(a), torch.sin(a)
    o = torch.ones([], device=dev, dtype=dt)
    z = torch.zeros([], device=dev, dtype=dt)
    return torch.stack([torch.stack([o,z,z]),
                        torch.stack([z,c,-s]),
                        torch.stack([z,s,c])])


def _ry(deg, dev, dt):
    a = torch.tensor(deg * np.pi / 180.0, device=dev, dtype=dt)
    c, s = torch.cos(a), torch.sin(a)
    o = torch.ones([], device=dev, dtype=dt)
    z = torch.zeros([], device=dev, dtype=dt)
    return torch.stack([torch.stack([c,z,s]),
                        torch.stack([z,o,z]),
                        torch.stack([-s,z,c])])


def _rz(deg, dev, dt):
    a = torch.tensor(deg * np.pi / 180.0, device=dev, dtype=dt)
    c, s = torch.cos(a), torch.sin(a)
    o = torch.ones([], device=dev, dtype=dt)
    z = torch.zeros([], device=dev, dtype=dt)
    return torch.stack([torch.stack([c,-s,z]),
                        torch.stack([s,c,z]),
                        torch.stack([z,z,o])])


def compose_world_rotation(rx, ry, rz, dev, dt):
    return _rz(rz, dev, dt) @ _ry(ry, dev, dt) @ _rx(rx, dev, dt)


# ======================================================================

# ======================================================================
print(f"\n[rotate] Rx={ROT_X_DEG}°, Ry={ROT_Y_DEG}°, Rz={ROT_Z_DEG}°  "
      f"→ applied to SMPL-H + ADT + CPF")

R_world_t  = compose_world_rotation(
    ROT_X_DEG, ROT_Y_DEG, ROT_Z_DEG, device, torch.float32)
R_world_np = R_world_t.cpu().numpy()
is_identity = np.allclose(R_world_np, np.eye(3), atol=1e-6)

if not is_identity:
    vertices_all        = vertices_all        @ R_world_np.T
    joints_world        = joints_world        @ R_world_t.T
    joints_seq_aligned  = joints_seq_aligned  @ R_world_np.T
    markers_seq_aligned = markers_seq_aligned @ R_world_np.T
else:
    print("  Rotation is the identity matrix; skipping.")


q_world    = matrix_to_quaternion(R_world_t)
q_root_old = axis_angle_to_quaternion(global_orient.detach())
q_root_new = quaternion_multiply(q_world.expand(F, -1), q_root_old)
pelvis_world_yup = final_out.joints[:, 0, :].detach()
transl_new       = pelvis_world_yup @ R_world_t.T


if not is_identity:
    cpf_q_raw = torch.from_numpy(aria_cpf_np[:, :4]).to(device)
    cpf_p_raw = torch.from_numpy(aria_cpf_np[:, 4:]).to(device)
    cpf_q_rot = quaternion_multiply(q_world.unsqueeze(0).expand(F, -1), cpf_q_raw)
    cpf_p_rot = cpf_p_raw @ R_world_t.T
    Ts_world_cpf_save = torch.cat([cpf_q_rot, cpf_p_rot], dim=-1) \
                              .cpu().numpy().astype(np.float32)
else:
    Ts_world_cpf_save = aria_cpf_np

print(f"Sample CPF z values after position rotation (expected head height: about 1.5-1.8m): "
      f"{Ts_world_cpf_save[:3, 6]}")


head_joint_zup = joints_world[:, 15, :].detach().cpu().numpy()
cpf_pos_zup    = Ts_world_cpf_save[:, 4:7]
delta_head     = cpf_pos_zup - head_joint_zup
print(f"CPF - head_joint   offset: "
      f"x={delta_head[:,0].mean():.3f}±{delta_head[:,0].std():.3f}, "
      f"y={delta_head[:,1].mean():.3f}±{delta_head[:,1].std():.3f}, "
      f"z={delta_head[:,2].mean():.3f}±{delta_head[:,2].std():.3f}")


if ENABLE_CPF_ALIGN and GLASSES_VERTEX_ID >= 0:
    glasses_vert_zup = vertices_all[:, GLASSES_VERTEX_ID, :]
    delta_glasses    = cpf_pos_zup - glasses_vert_zup
    print(f"CPF - glasses_vert offset (target≈0): "
          f"x={delta_glasses[:,0].mean():.4f}±{delta_glasses[:,0].std():.4f}, "
          f"y={delta_glasses[:,1].mean():.4f}±{delta_glasses[:,1].std():.4f}, "
          f"z={delta_glasses[:,2].mean():.4f}±{delta_glasses[:,2].std():.4f}")
    dist_mean = float(np.linalg.norm(delta_glasses, axis=-1).mean())
    print(f"  └─ Mean Euclidean distance: {dist_mean*100:.2f} cm")


# ======================================================================

# ======================================================================
foot_indices = [7, 8, 10, 11]
foot_z  = joints_world[:, foot_indices, 2].detach().cpu().numpy()
floor_z = float(np.percentile(vertices_all[:, :, 2], 0.1))
print(f"[floor] Estimated floor z ≈ {floor_z:.3f} m(from SMPL-H shoe soles, expected near 0)")

floor_z_old = float(np.percentile(foot_z, 0.5))
print(f"[floor] (the old foot-joint percentile formula would give {floor_z_old:.3f} m,"
      f"difference: {(floor_z - floor_z_old)*100:.1f} cm)")

contacts = (foot_z < (floor_z + CONTACT_THRESHOLD)).astype(np.float32)
contacts = contacts[None, ...]   # (1,F,4)


print("\n=== z distribution diagnostics(z-up after rotate)===")
mz = markers_seq_aligned[:, :, 2]
jz = joints_seq_aligned[:, :, 2]
vz = vertices_all[:, :, 2]
adt_foot_z = joints_seq_aligned[:, [46, 50], 2]

print(f"ADT markers z   1%ile: {np.percentile(mz, 1):.3f}  (expected > 0.05 m)")
print(f"ADT joints  z   1%ile: {np.percentile(jz, 1):.3f}")
print(f"ADT toes (46,50) 1%ile: {np.percentile(adt_foot_z, 1):.3f}  (expected ≈ 0)")
print(f"SMPL-H mesh vertex z 1%ile: {np.percentile(vz, 0.1):.3f}  (= shoe soles)")
print(f"Current floor_z         : {floor_z:.3f}  (from SMPL-H shoe soles [v5])")


# ======================================================================

# ======================================================================
print("\n" + "=" * 60)
print("Step 10: Convert → EgoAllo .npz format")
print("=" * 60)

body_quats = axis_angle_to_quaternion(
    body_pose.detach().reshape(F, 21, 3))
left_hand_quats = axis_angle_to_quaternion(
    left_hand_pose.detach().reshape(F, 15, 3))
right_hand_quats = axis_angle_to_quaternion(
    right_hand_pose.detach().reshape(F, 15, 3))

Ts_world_root = torch.cat([q_root_new, transl_new], dim=-1).unsqueeze(0)

assert Ts_world_cpf_save.shape[0] == F, \
    f"[BUG] CPF frame count {Ts_world_cpf_save.shape[0]} ≠ root frame count {F}"

body_quats_np       = body_quats.cpu().numpy()[None, ...]
left_hand_quats_np  = left_hand_quats.cpu().numpy()[None, ...]
right_hand_quats_np = right_hand_quats.cpu().numpy()[None, ...]
Ts_world_root_np    = Ts_world_root.cpu().numpy()
betas_np            = betas.detach().cpu().numpy()
frame_nums          = np.arange(START_INDEX, START_INDEX + F)
timestamps_ns_save  = aria_ts_slice


# ======================================================================

# ======================================================================
if SAVE_NPZ:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp     = time.strftime("%Y%m%d-%H%M%S")
    name      = f"{stamp}_{START_INDEX}-{START_INDEX + F}"
    npz_path  = OUTPUT_DIR / f"{name}.npz"
    yaml_path = OUTPUT_DIR / f"{name}_args.yaml"

    np.savez(
        npz_path,
        Ts_world_cpf     = Ts_world_cpf_save,
        Ts_world_root    = Ts_world_root_np,
        body_quats       = body_quats_np,
        left_hand_quats  = left_hand_quats_np,
        right_hand_quats = right_hand_quats_np,
        contacts         = contacts,
        betas            = betas_np,
        frame_nums       = frame_nums,
        timestamps_ns    = timestamps_ns_save,
    )
    yaml_path.write_text(yaml.dump({
        "source_json"          : str(JSON_PATH),
        "smplh_model_path"     : str(SMPLH_PATH),
        "start_index"          : int(START_INDEX),
        "traj_length"          : int(F),
        "rot_x_deg"            : ROT_X_DEG,
        "rot_y_deg"            : ROT_Y_DEG,
        "rot_z_deg"            : ROT_Z_DEG,
        "cpf_rotation_applied" : True,
        "cpf_source"           : "aria_mps_real_rotated_to_zup",
        "contact_threshold_m"  : float(CONTACT_THRESHOLD),
        "floor_z_m"            : float(floor_z),
        "floor_z_source"       : "smplh_mesh_vertex_0.1pct",
        "cpf_align_enabled"    : bool(ENABLE_CPF_ALIGN),                  # [v6]
        "cpf_align_loss_w"     : float(CPF_ALIGN_LOSS_W) if ENABLE_CPF_ALIGN else None,
        "glasses_vertex_id"    : int(GLASSES_VERTEX_ID) if ENABLE_CPF_ALIGN else None,
        "num_samples"          : 1,
        "ts_match_err_ms_mean" : float(dt_ms.mean()),
        "ts_match_err_ms_max"  : float(dt_ms.max()),
    }, allow_unicode=True))

    print(f"\n✅ Saved GT in EgoAllo format:")
    print(f"   {npz_path}")
    print(f"   {yaml_path}")
    print("   Field shapes:")
    for k, v in [
        ("Ts_world_cpf",     Ts_world_cpf_save),
        ("Ts_world_root",    Ts_world_root_np),
        ("body_quats",       body_quats_np),
        ("left_hand_quats",  left_hand_quats_np),
        ("right_hand_quats", right_hand_quats_np),
        ("contacts",         contacts),
        ("betas",            betas_np),
        ("frame_nums",       frame_nums),
        ("timestamps_ns",    timestamps_ns_save),
    ]:
        print(f"      {k:<20} {v.shape}")


# ======================================================================

# ======================================================================
print("\n" + "=" * 60)
print("Step 12: Comparison and validation")
print("=" * 60)

ea_npz_list = sorted((TRAJ_ROOT / "egoallo_outputs").glob("*.npz")) \
              if SAVE_NPZ else []

if ea_npz_list:
    ea_path = ea_npz_list[-1]
    print(f"Comparison file: {ea_path.name}")
    ea     = np.load(ea_path)
    gt_npz = np.load(npz_path)

    gt_ts = gt_npz['timestamps_ns']
    ea_ts = ea['timestamps_ns']

    print("\n[Timestamp comparison]")
    print(f"  GT timestamps_ns[0:3]: {gt_ts[0:3]}")
    print(f"  EA timestamps_ns[0:3]: {ea_ts[0:3]}")
    if len(gt_ts) > 1:
        print(f"  GT frame rate: {1e9/np.diff(gt_ts[:10]).mean():.1f} FPS")
    if len(ea_ts) > 1:
        print(f"  EA frame rate: {1e9/np.diff(ea_ts[:10]).mean():.1f} FPS")

    overlap_start = max(gt_ts[0], ea_ts[0])
    overlap_end   = min(gt_ts[-1], ea_ts[-1])
    gt_mask = (gt_ts >= overlap_start) & (gt_ts <= overlap_end)
    ea_mask = (ea_ts >= overlap_start) & (ea_ts <= overlap_end)
    print(f"\n  Timestamp overlap: GT={gt_mask.sum()} frames, EA={ea_mask.sum()} frames")

    if gt_mask.sum() > 10 and ea_mask.sum() > 10:
        ea_ts_ovlp  = ea_ts[ea_mask]
        ea_ovlp_idx = np.where(ea_mask)[0]
        match_in_gt = np.array(
            [np.argmin(np.abs(gt_ts - t)) for t in ea_ts_ovlp],
            dtype=np.int64,
        )
        n_cpf  = gt_npz['Ts_world_cpf'].shape[0]
        m_cpf  = np.clip(match_in_gt, 0, n_cpf - 1)
        T_cmp  = min(len(match_in_gt), len(ea_ovlp_idx))

        print("\n[Ts_world_cpf error (after rotation, expected near 0)]")
        cpf_gt  = gt_npz['Ts_world_cpf'][m_cpf[:T_cmp]]
        cpf_ea  = ea['Ts_world_cpf'][ea_ovlp_idx[:T_cmp]]
        pos_err = np.linalg.norm(cpf_gt[:, 4:7] - cpf_ea[:, 4:7], axis=-1)
        quat_dot = np.abs((cpf_gt[:, :4] * cpf_ea[:, :4]).sum(-1)).mean()
        print(f"  Position error: mean={pos_err.mean()*100:.2f} cm  "
              f"max={pos_err.max()*100:.2f} cm")
        print(f"  Orientation consistency: |dot|={quat_dot:.4f}(target > 0.99)")
        if pos_err.mean() < 5.0:
            print("  ✅ CPF positions are approximately aligned(< 5cm)")
        else:
            print("  ⚠  CPF still has an offset")

        print("\n[Root joint positions (first 3 overlapping frames)]")
        r_gt = gt_npz['Ts_world_root'][0, match_in_gt[:3], 4:7]
        r_ea = ea['Ts_world_root'][0, ea_ovlp_idx[:3], 4:7]
        print(f"  GT xyz:\n{r_gt}")
        print(f"  EA xyz:\n{r_ea}")
        r_err = np.linalg.norm(
            gt_npz['Ts_world_root'][0, match_in_gt[:T_cmp], 4:7]
            - ea['Ts_world_root'][0, ea_ovlp_idx[:T_cmp], 4:7], axis=-1)
        print(f"  Root joint position error: mean={r_err.mean()*100:.1f} cm  "
              f"max={r_err.max()*100:.1f} cm")

        print("\n[Root joint quaternion consistency]")
        q_gt = gt_npz['Ts_world_root'][0, match_in_gt[:T_cmp], :4]
        q_ea = ea['Ts_world_root'][0, ea_ovlp_idx[:T_cmp], :4]
        dot  = np.abs((q_gt * q_ea).sum(-1)).mean()
        print(f"  |GT·EA| mean: {dot:.4f}(target > 0.8)")
        if dot > 0.8:
            print("  ✅ Orientations aligned")

    print("\n[Root joint trajectory range (expected z: about 0.8~1.2m)]")
    gt_r = gt_npz['Ts_world_root'][0, :, 4:7]
    ea_r = ea['Ts_world_root'][0, :, 4:7]
    print(f"  GT  x:{gt_r[:,0].min():.2f}~{gt_r[:,0].max():.2f}  "
          f"y:{gt_r[:,1].min():.2f}~{gt_r[:,1].max():.2f}  "
          f"z:{gt_r[:,2].min():.2f}~{gt_r[:,2].max():.2f}")
    print(f"  EA  x:{ea_r[:,0].min():.2f}~{ea_r[:,0].max():.2f}  "
          f"y:{ea_r[:,1].min():.2f}~{ea_r[:,1].max():.2f}  "
          f"z:{ea_r[:,2].min():.2f}~{ea_r[:,2].max():.2f}")

    print("\n[CPF trajectory z (head height, expected about 1.5~1.8m)]")
    gt_cpf_z = gt_npz['Ts_world_cpf'][:, 6]
    ea_cpf_z = ea['Ts_world_cpf'][:, 6]
    print(f"  GT CPF z: {gt_cpf_z.mean():.3f} ± {gt_cpf_z.std():.3f} m")
    print(f"  EA CPF z: {ea_cpf_z.mean():.3f} ± {ea_cpf_z.std():.3f} m")
else:
    print("(No inference npz found; skipping comparison)")

print("=" * 60)


# ======================================================================

# ======================================================================
print("\nComputing original SMPL-H T-pose for visual comparison ...")
smplh_ref = smplx.create(
    model_path=str(SMPLH_PATH), model_type="smplh", gender="neutral",
    use_pca=False, num_betas=10, batch_size=1, ext="npz",
).to(device)

_z1 = dict(global_orient=torch.zeros(1,3,device=device),
           body_pose=torch.zeros(1,63,device=device),
           left_hand_pose=torch.zeros(1,45,device=device),
           right_hand_pose=torch.zeros(1,45,device=device),
           transl=torch.zeros(1,3,device=device))
with torch.no_grad():
    tpose_default_verts = smplh_ref(
        **_z1, betas=torch.zeros(1,10,device=device)
    ).vertices[0].cpu().numpy()
    tpose_shaped_verts = smplh_ref(
        **_z1, betas=betas.detach()
    ).vertices[0].cpu().numpy()

if not is_identity:
    tpose_default_verts = tpose_default_verts @ R_world_np.T
    tpose_shaped_verts  = tpose_shaped_verts  @ R_world_np.T


# ======================================================================

# ======================================================================
if not VISUALIZE:
    print("\nVISUALIZE=False,script finished.")
    raise SystemExit(0)

joint_colors  = np.tile([255,   0,   0],
                        (joints_seq_aligned.shape[1], 1)).astype(np.uint8)
marker_colors = np.tile([  0, 153, 255],
                        (markers_seq_aligned.shape[1], 1)).astype(np.uint8)

server = viser.ViserServer(host="0.0.0.0", port=8080)
print("\n✅ viser started → Open in a browser: http://localhost:8080")
print("   Remote server: ssh -L 8080:localhost:8080 user@server")

with server.gui.add_folder("▶  Playback controls"):
    gui_playing = server.gui.add_checkbox("Autoplay", initial_value=False)
    gui_frame   = server.gui.add_slider("Frame", min=0, max=F-1, step=1, initial_value=0)
    gui_fps     = server.gui.add_slider("FPS", min=1, max=60, step=1, initial_value=10)

with server.gui.add_folder("👁  Display options"):
    gui_show_mesh    = server.gui.add_checkbox("Fitted SMPL-H mesh",   initial_value=True)
    gui_show_joints  = server.gui.add_checkbox("ADT joints (red)",     initial_value=True)
    gui_show_markers = server.gui.add_checkbox("ADT markers (blue)",     initial_value=False)
    gui_show_cpf     = server.gui.add_checkbox("Aria CPF axes",    initial_value=True)
    gui_show_root    = server.gui.add_checkbox("Root joint axes",        initial_value=False)
    gui_show_floor   = server.gui.add_checkbox("Floor mesh",            initial_value=True)

    gui_show_glasses = server.gui.add_checkbox(
        "Glasses alignment vertex (green)", initial_value=ENABLE_CPF_ALIGN)

with server.gui.add_folder("🆚 Original SMPL-H comparison"):
    gui_show_tpose_default = server.gui.add_checkbox(
        "Default T-pose (gray-white)", initial_value=True)
    gui_show_tpose_shaped  = server.gui.add_checkbox(
        "Shaped T-pose (orange)", initial_value=False)
    gui_tpose_off_x = server.gui.add_slider(
        "Reference X offset (m)", min=-3.0, max=3.0, step=0.05, initial_value=1.5)
    gui_tpose_gap   = server.gui.add_slider(
        "Spacing between models (m)", min=0.3, max=2.0, step=0.05, initial_value=0.8)

_DV = np.zeros((3,3), dtype=np.float32)
_DF = np.array([[0,1,2]], dtype=np.int32)


def _hide_mesh(n):
    server.scene.add_mesh_simple(n, vertices=_DV, faces=_DF, opacity=0.0)


def _hide_pts(n):
    server.scene.add_point_cloud(n,
        points=np.zeros((1,3),np.float32),
        colors=np.zeros((1,3),np.uint8), point_size=0.0)


def render_frame(idx: int):
    if gui_show_mesh.value:
        server.scene.add_mesh_simple(
            "/smplh/body", vertices=vertices_all[idx], faces=faces,
            color=(0.55, 0.72, 0.92), opacity=1.0, flat_shading=False)
    else:
        _hide_mesh("/smplh/body")

    off_a = np.array([gui_tpose_off_x.value, 0.0, 0.0], np.float32)
    off_b = off_a + np.array([gui_tpose_gap.value, 0.0, 0.0], np.float32)

    if gui_show_tpose_default.value:
        server.scene.add_mesh_simple(
            "/ref/default", vertices=tpose_default_verts+off_a, faces=faces,
            color=(0.85,0.85,0.85), opacity=0.85, flat_shading=False)
    else:
        _hide_mesh("/ref/default")

    if gui_show_tpose_shaped.value:
        server.scene.add_mesh_simple(
            "/ref/shaped", vertices=tpose_shaped_verts+off_b, faces=faces,
            color=(0.95,0.78,0.55), opacity=0.85, flat_shading=False)
    else:
        _hide_mesh("/ref/shaped")

    if gui_show_joints.value:
        server.scene.add_point_cloud(
            "/adt/joints", points=joints_seq_aligned[idx],
            colors=joint_colors, point_size=0.025)
    else:
        _hide_pts("/adt/joints")

    if gui_show_markers.value:
        server.scene.add_point_cloud(
            "/adt/markers", points=markers_seq_aligned[idx],
            colors=marker_colors, point_size=0.012)
    else:
        _hide_pts("/adt/markers")

    if gui_show_cpf.value:
        cpf = Ts_world_cpf_save[idx]
        server.scene.add_frame(
            "/aria/cpf",
            wxyz=cpf[:4].astype(np.float32),
            position=cpf[4:].astype(np.float32),
            axes_length=0.15, axes_radius=0.006)
    else:
        server.scene.add_frame("/aria/cpf", axes_length=0.0, axes_radius=0.0)

    if gui_show_root.value:
        root = Ts_world_root_np[0, idx]
        server.scene.add_frame(
            "/smplh/root",
            wxyz=root[:4].astype(np.float32),
            position=root[4:].astype(np.float32),
            axes_length=0.12, axes_radius=0.005)
    else:
        server.scene.add_frame("/smplh/root", axes_length=0.0, axes_radius=0.0)


    if gui_show_glasses.value and ENABLE_CPF_ALIGN and GLASSES_VERTEX_ID >= 0:
        gpt = vertices_all[idx, GLASSES_VERTEX_ID][None, :].astype(np.float32)
        server.scene.add_point_cloud(
            "/smplh/glasses_vertex",
            points=gpt,
            colors=np.array([[0, 255, 0]], np.uint8),
            point_size=0.03,
        )
    else:
        _hide_pts("/smplh/glasses_vertex")

    if gui_show_floor.value:
        sz = 6.0
        gv = np.array([
            [-sz,-sz,floor_z],[sz,-sz,floor_z],
            [sz,sz,floor_z],  [-sz,sz,floor_z],
        ], np.float32)
        gf = np.array([[0,1,2],[0,2,3]], np.int32)
        server.scene.add_mesh_simple(
            "/floor", vertices=gv, faces=gf,
            color=(0.78,0.78,0.78), opacity=0.35, flat_shading=True)
    else:
        _hide_mesh("/floor")


def _redraw(_=None):
    render_frame(gui_frame.value)


for _w in (gui_frame, gui_show_mesh, gui_show_joints, gui_show_markers,
           gui_show_cpf, gui_show_root, gui_show_floor, gui_show_glasses,
           gui_show_tpose_default, gui_show_tpose_shaped,
           gui_tpose_off_x, gui_tpose_gap):
    _w.on_update(_redraw)

render_frame(0)


# ======================================================================

# ======================================================================
current = 0
while True:
    if gui_playing.value:
        current = (current + 1) % F
        gui_frame.value = current
        time.sleep(1.0 / max(1, gui_fps.value))
    else:
        time.sleep(0.02)