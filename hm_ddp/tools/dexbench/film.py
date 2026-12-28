"""film.py TASK STATES.npz[:KEY] STEP_S OUT.mp4 [--shot T]: the robot on the left, the recorded human hands and objects on the right."""
import subprocess, sys, numpy as np, mujoco, h2r_io
from scipy.spatial.transform import Rotation as R
task, src, step, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]; f, _, key = src.partition(":"); X = np.load(f)[key or "xs"]; t = h2r_io.load_task(task); d = t.demo; time = np.asarray(d.time_s); W, H, FPS = 640, 720, 50; sides, parts = list(t.hand_sides), list(d.part_order); FREE = mujoco.mjtJoint.mjJNT_FREE
def model(human):
    s = mujoco.MjSpec.from_file(str(t.scene_xml)); s.visual.global_.offwidth, s.visual.global_.offheight = W, H
    for q in ("left", "right"):
        if human or q not in sides: s.delete(s.body(f"{q}_wrist_carriage"))
    if human:
        for q in sides:
            h = d.hands[q]; s.add_mesh(name=f"human_{q}", uservert=h.vertices_m[0].ravel(), userface=np.asarray(h.faces).ravel().astype(int), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL); s.worldbody.add_geom(name=f"human_{q}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"human_{q}", contype=0, conaffinity=0, rgba=[.87, .68, .56, 1])
    s.add_texture(name="back", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, rgb1=[.95, .95, .96], rgb2=[.95, .95, .96], width=64, height=384)
    m = s.compile()
    for g in range(m.ngeom):
        if m.geom(g).name == "table": m.geom_group[g], m.geom_matid[g], m.geom_rgba[g] = 0, -1, [.78, .79, .81, 1]
        n = m.body(m.geom_bodyid[g]).name
        if n.startswith("object_"): m.geom_matid[g] = -1; m.geom_rgba[g, :3] = [[.86, .45, .16], [.25, .47, .72]][parts.index(n[7:])]
    m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = .35, .5; return m
A, B = model(False), model(True); da, db = mujoco.MjData(A), mujoco.MjData(B)
obj = np.concatenate([d.part_pose(p)[0] for p in parts]); tips = np.concatenate([d.hands[s].vertices_m[::5].reshape(-1, 3) for s in sides]); lo, hi = np.minimum(obj.min(0), np.quantile(tips, .02, 0)), np.maximum(obj.max(0), np.quantile(tips, .98, 0))
cam = mujoco.MjvCamera(); cam.lookat[:] = (lo+hi)/2; cam.distance = 1.9*np.linalg.norm(hi-lo)/1.2+.1; cam.azimuth, cam.elevation = 180, -30
for a in sys.argv[5:]:
    if a.startswith("view="): v = [float(x) for x in a[5:].split(",")]; cam.azimuth, cam.elevation = v[:2]; cam.distance *= v[2]
opt = mujoco.MjvOption(); opt.geomgroup[3:] = 0
ra, rb = mujoco.Renderer(A, H, W), mujoco.Renderer(B, H, W)
def human(k):
    m = B; at = np.interp(k, time, np.arange(len(time))); i = min(int(at), len(time)-2); w = at-i
    for p in parts: x, q = d.part_pose(p); a = m.joint(f"object_{p}_free").qposadr[0]; db.qpos[a:a+3] = (1-w)*x[i]+w*x[i+1]; r = R.from_quat(q[[i, i+1]], scalar_first=True); db.qpos[a+3:a+7] = (r[0]*R.from_rotvec(w*(r[0].inv()*r[1]).as_rotvec())).as_quat(scalar_first=True)
    for s in sides:
        g = m.geom(f"human_{s}").id; n = m.geom_dataid[g]; m.geom_pos[g], m.geom_quat[g] = 0, [1, 0, 0, 0]; v = (1-w)*d.hands[s].vertices_m[i]+w*d.hands[s].vertices_m[i+1]; a, c = m.mesh_vertadr[n], m.mesh_vertnum[n]; assert c == len(v); m.mesh_vert[a:a+c] = v
        fa, fc = m.mesh_faceadr[n], m.mesh_facenum[n]; F = m.mesh_face[fa:fa+fc]; e = np.cross(v[F[:, 1]]-v[F[:, 0]], v[F[:, 2]]-v[F[:, 0]]); N = np.zeros((m.mesh_normalnum[n], 3)); FN = m.mesh_facenormal[fa:fa+fc]
        for j in range(3): np.add.at(N, FN[:, j], e)
        m.mesh_normal[m.mesh_normaladr[n]:m.mesh_normaladr[n]+len(N)] = N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); rb._gl_context.make_current(); mujoco.mjr_uploadMesh(m, rb._mjr_context, n)
    mujoco.mj_forward(m, db)
def robot(k):
    x = X[min(round(k/step), len(X)-1)]; ns = {A.joint(j).name: A.jnt_qposadr[j] for j in range(A.njnt)}; F = SRC
    for n, a in ns.items(): j = F.joint(n); w = 7 if A.jnt_type[A.joint(n).id] == FREE else 1; da.qpos[a:a+w] = x[j.qposadr[0]:j.qposadr[0]+w]
    mujoco.mj_forward(A, da)
SRC = A if X.shape[1] in (A.nq, A.nq+A.nv) else mujoco.MjModel.from_xml_path(str(t.scene_xml))
def frame(k):
    robot(k); human(k); I = []
    for r, dd in ((ra, da), (rb, db)): r.update_scene(dd, camera=cam, scene_option=opt); I.append(r.render())
    I[1][:, :2] = 255; return np.concatenate(I, 1)
if "--shot" in sys.argv:
    from PIL import Image; Image.fromarray(np.concatenate([frame(float(k)) for k in sys.argv[sys.argv.index("--shot")+1].split(",")], 0)).resize((960, -1) if False else (900, 506*len(sys.argv[sys.argv.index("--shot")+1].split(",")))).save(out)
else:
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2*W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for k in np.r_[np.zeros(25), np.arange(0, time[-1], 1/FPS), np.full(40, time[-1])]: p.stdin.write(frame(k).tobytes())
    p.stdin.close(); assert p.wait() == 0; print("saved", out)
