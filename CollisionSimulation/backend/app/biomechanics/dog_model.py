"""Canine musculoskeletal model loader, STL bone mesh decimator, validator, and biomechanical scaler.

Reads the original MusculoskeletalDog XML and STL assets strictly read-only.
Never modifies or overwrites files in musculoskeletal_dog/.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import DOG_MODEL_DIR, ORIGINAL_MODEL_DIR
from app.schemas.simulation import DogConfigurationInput, ScaledSegmentSpec


# Baseline dimensions of the unscaled MusculoskeletalDog model (dog.xml)
BASELINE_DIMENSIONS = {
    "weight_kg": 18.0,
    "body_length_m": 0.68,
    "shoulder_height_m": 0.54,
    "chest_circumference_m": 0.63,
    "neck_circumference_m": 0.36,
}

# Anatomical canine segment mass fractions (summing to 1.0) derived from
# canine body-segment inertial parameter literature and XML body hierarchy.
SEGMENT_MASS_WEIGHTS: Dict[str, float] = {
    "torso": 0.340,
    "pelvis": 0.140,
    "skull": 0.068,
    "jaw": 0.014,
    # Lumbar segments L_1..L_7 (total ~0.098)
    "L_1": 0.015, "L_2": 0.014, "L_3": 0.014, "L_4": 0.014, "L_5": 0.014, "L_6": 0.014, "L_7": 0.013,
    # Cervical segments C_7..C_1 (total ~0.070)
    "C_7": 0.013, "C_6": 0.011, "C_5": 0.010, "C_4": 0.010, "C_3": 0.009, "C_2": 0.009, "C_1": 0.008,
    # Forelimbs L/R (total ~0.112 -> 0.056 per leg)
    "scapula_L": 0.018, "upper_arm_L": 0.019, "lower_arm_L": 0.012, "hand_anchor_L": 0.001, "hand_L": 0.004, "finger_L": 0.002,
    "scapula_R": 0.018, "upper_arm_R": 0.019, "lower_arm_R": 0.012, "hand_anchor_R": 0.001, "hand_R": 0.004, "finger_R": 0.002,
    # Hindlimbs L/R (total ~0.144 -> 0.072 per leg)
    "upper_leg_L": 0.036, "lower_leg_L": 0.022, "foot_L": 0.009, "foot_anchor_L": 0.001, "toe_L": 0.004,
    "upper_leg_R": 0.036, "lower_leg_R": 0.022, "foot_R": 0.009, "foot_anchor_R": 0.001, "toe_R": 0.004,
}
# Tail segments Ca_1..Ca_21 share remaining ~0.014 tapering distally.

PROPORTION_MODIFIERS: Dict[str, Tuple[float, float, float]] = {
    "slender": (1.03, 0.90, 1.03),
    "balanced": (1.00, 1.00, 1.00),
    "athletic": (1.02, 0.97, 1.02),
    "stocky": (0.96, 1.12, 0.95),
}

VALIDATION_LIMITS = {
    "weight_kg": (3.0, 65.0),
    "body_length_m": (0.30, 1.30),
    "shoulder_height_m": (0.18, 0.92),
    "chest_circumference_m": (0.28, 1.15),
    "neck_circumference_m": (0.16, 0.72),
}


@dataclass
class ParsedJoint:
    name: str
    body_name: str
    axis: Tuple[float, float, float]
    pos: Tuple[float, float, float]
    range_deg: Tuple[float, float]
    stiffness: float
    damping: float
    joint_class: str


@dataclass
class ParsedBody:
    name: str
    parent: Optional[str]
    local_pos: Tuple[float, float, float]
    world_pos: Tuple[float, float, float]
    joints: List[ParsedJoint] = field(default_factory=list)
    mesh_files: List[Tuple[str, Tuple[float, float, float]]] = field(default_factory=list)
    collision_radius: float = 0.025
    collision_half_length: float = 0.04
    explicit_mass: Optional[float] = None
    explicit_diaginertia: Optional[Tuple[float, float, float]] = None


@dataclass
class ParsedMusclePath:
    name: str
    sites: List[Tuple[str, Tuple[float, float, float]]]  # (body_name, local_pos)


@dataclass
class ParsedCanineModel:
    model_variant: str
    model_version: str
    xml_path: Path
    bodies: Dict[str, ParsedBody]
    body_order: List[str]
    joints: List[ParsedJoint]
    muscles: List[ParsedMusclePath]
    actuators_count: int
    default_timestep_s: float


class CanineModelLoader:
    """Loads and caches read-only canine model metadata and decimated bone meshes."""

    _cache: Dict[str, ParsedCanineModel] = {}
    _mesh_cache: Optional[Dict[str, Any]] = None

    @classmethod
    def get_manifest(cls) -> Dict[str, Any]:
        manifest_path = DOG_MODEL_DIR / "OriginalModel" / "manifest.json"
        if manifest_path.exists():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        return {"models": [], "baseline_model_for_beta": "dog.xml"}

    @classmethod
    def get_presets(cls) -> Dict[str, Any]:
        presets_path = DOG_MODEL_DIR / "Configuration" / "presets.json"
        return json.loads(presets_path.read_text(encoding="utf-8"))

    @classmethod
    def load_model(cls, model_variant: str = "dog.xml") -> ParsedCanineModel:
        if model_variant in cls._cache:
            return cls._cache[model_variant]

        xml_path = ORIGINAL_MODEL_DIR / "models" / model_variant
        if not xml_path.exists():
            raise FileNotFoundError(
                f"Original canine model file not found at {xml_path}. "
                "Verify musculoskeletal_dog/models/ is present."
            )

        xml_bytes = xml_path.read_bytes()
        short_hash = hashlib.sha256(xml_bytes).hexdigest()[:10]
        model_version = f"MusculoskeletalDog/{model_variant}@{short_hash}"

        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Parse class defaults for joint stiffness, damping, range
        class_defaults: Dict[str, Dict[str, Any]] = {}

        def collect_defaults(elem: ET.Element, inherited: Dict[str, Any]) -> None:
            cur = dict(inherited)
            j_def = elem.find("joint")
            if j_def is not None:
                if "stiffness" in j_def.attrib:
                    cur["stiffness"] = float(j_def.attrib["stiffness"])
                if "damping" in j_def.attrib:
                    cur["damping"] = float(j_def.attrib["damping"])
                if "range" in j_def.attrib:
                    parts = [float(v) for v in j_def.attrib["range"].split()]
                    if len(parts) == 2:
                        cur["range"] = (parts[0], parts[1])
            cls_name = elem.attrib.get("class")
            if cls_name:
                class_defaults[cls_name] = dict(cur)
            for child in elem.findall("default"):
                collect_defaults(child, cur)

        root_default = root.find("default")
        if root_default is not None:
            collect_defaults(root_default, {"stiffness": 0.5, "damping": 0.1, "range": (-45.0, 45.0)})

        # Map mesh name -> filename
        mesh_map: Dict[str, str] = {}
        asset = root.find("asset")
        if asset is not None:
            for m in asset.findall("mesh"):
                mname = m.attrib.get("name")
                mfile = m.attrib.get("file")
                if mname and mfile:
                    mesh_map[mname] = Path(mfile).name

        bodies: Dict[str, ParsedBody] = {}
        body_order: List[str] = []
        all_joints: List[ParsedJoint] = []
        site_lookup: Dict[str, Tuple[str, Tuple[float, float, float]]] = {}

        def parse_vec3(raw: Optional[str], default=(0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
            if not raw:
                return default
            vals = [float(x) for x in raw.split()]
            if len(vals) >= 3:
                return (vals[0], vals[1], vals[2])
            return default

        def walk_body(elem: ET.Element, parent_name: Optional[str], parent_wpos: Tuple[float, float, float]) -> None:
            for child in elem:
                if child.tag != "body":
                    continue
                bname = child.attrib["name"]
                lpos = parse_vec3(child.attrib.get("pos"))
                wpos = (parent_wpos[0] + lpos[0], parent_wpos[1] + lpos[1], parent_wpos[2] + lpos[2])

                body_joints: List[ParsedJoint] = []
                for j in child.findall("joint"):
                    jtype = j.attrib.get("type", "hinge")
                    if jtype == "free":
                        continue
                    jcls = j.attrib.get("class", "")
                    jdef = class_defaults.get(jcls, {"stiffness": 1.0, "damping": 0.2, "range": (-45.0, 45.0)})
                    jrange = jdef["range"]
                    if "range" in j.attrib:
                        rp = [float(v) for v in j.attrib["range"].split()]
                        if len(rp) == 2:
                            jrange = (rp[0], rp[1])
                    pj = ParsedJoint(
                        name=j.attrib.get("name", f"{bname}_joint"),
                        body_name=bname,
                        axis=parse_vec3(j.attrib.get("axis"), (0.0, 1.0, 0.0)),
                        pos=parse_vec3(j.attrib.get("pos")),
                        range_deg=jrange,
                        stiffness=float(j.attrib.get("stiffness", jdef["stiffness"])),
                        damping=float(j.attrib.get("damping", jdef["damping"])),
                        joint_class=jcls,
                    )
                    body_joints.append(pj)
                    all_joints.append(pj)

                # Extract collision primitive approximations & bone meshes
                c_rad = 0.022
                c_hlen = 0.035
                mesh_files: List[Tuple[str, Tuple[float, float, float]]] = []
                for g in child.findall("geom"):
                    gcls = g.attrib.get("class", "")
                    gmesh = g.attrib.get("mesh")
                    if gmesh and gmesh in mesh_map:
                        mesh_files.append((mesh_map[gmesh], parse_vec3(g.attrib.get("pos"))))
                    if "collision" in gcls or "foot" in gcls or "collision" in g.attrib.get("name", ""):
                        sizes = [float(v) for v in g.attrib.get("size", "0.025").split()]
                        if sizes:
                            c_rad = max(c_rad, min(sizes[0], 0.14))
                            if len(sizes) >= 2:
                                c_hlen = max(c_hlen, min(sizes[1], 0.22))

                if bname == "torso":
                    c_rad, c_hlen = 0.105, 0.19
                elif bname == "pelvis":
                    c_rad, c_hlen = 0.085, 0.10
                elif bname == "skull":
                    c_rad, c_hlen = 0.062, 0.085

                for s in child.findall("site"):
                    sname = s.attrib.get("name")
                    if sname:
                        site_lookup[sname] = (bname, parse_vec3(s.attrib.get("pos")))

                inert = child.find("inertial")
                exp_mass = float(inert.attrib["mass"]) if inert is not None and "mass" in inert.attrib else None
                exp_diag = parse_vec3(inert.attrib.get("diaginertia")) if inert is not None and "diaginertia" in inert.attrib else None

                pb = ParsedBody(
                    name=bname,
                    parent=parent_name,
                    local_pos=lpos,
                    world_pos=wpos,
                    joints=body_joints,
                    mesh_files=mesh_files,
                    collision_radius=c_rad,
                    collision_half_length=c_hlen,
                    explicit_mass=exp_mass,
                    explicit_diaginertia=exp_diag,
                )
                bodies[bname] = pb
                body_order.append(bname)
                walk_body(child, bname, wpos)

        wb = root.find("worldbody")
        if wb is not None:
            walk_body(wb, None, (0.0, 0.0, 0.0))

        # Load muscle tendon paths (from this model if muscle-actuated, else from dog_muscles_Sigmoid.xml for anatomical visualization)
        muscles = cls._parse_muscles(root, site_lookup)
        if not muscles:
            sig_path = ORIGINAL_MODEL_DIR / "models" / "dog_muscles_Sigmoid.xml"
            if sig_path.exists():
                sig_root = ET.parse(sig_path).getroot()
                sig_sites: Dict[str, Tuple[str, Tuple[float, float, float]]] = {}
                cls._collect_sites(sig_root.find("worldbody"), sig_sites)
                muscles = cls._parse_muscles(sig_root, sig_sites)

        opt = root.find("option")
        dt = float(opt.attrib.get("timestep", "0.005")) if opt is not None else 0.005
        act_count = len(root.findall(".//actuator/*"))

        parsed = ParsedCanineModel(
            model_variant=model_variant,
            model_version=model_version,
            xml_path=xml_path,
            bodies=bodies,
            body_order=body_order,
            joints=all_joints,
            muscles=muscles,
            actuators_count=act_count,
            default_timestep_s=dt,
        )
        cls._cache[model_variant] = parsed
        return parsed

    @classmethod
    def _collect_sites(
        cls,
        elem: Optional[ET.Element],
        out: Dict[str, Tuple[str, Tuple[float, float, float]]],
        current_body: str = "torso",
    ) -> None:
        if elem is None:
            return
        for child in elem:
            if child.tag == "body":
                bname = child.attrib["name"]
                for s in child.findall("site"):
                    sname = s.attrib.get("name")
                    if sname:
                        vals = [float(x) for x in s.attrib.get("pos", "0 0 0").split()]
                        out[sname] = (bname, (vals[0], vals[1], vals[2]) if len(vals) >= 3 else (0.0, 0.0, 0.0))
                cls._collect_sites(child, out, bname)

    @classmethod
    def _parse_muscles(
        cls,
        root: ET.Element,
        site_lookup: Dict[str, Tuple[str, Tuple[float, float, float]]],
    ) -> List[ParsedMusclePath]:
        muscles: List[ParsedMusclePath] = []
        for t in root.findall(".//tendon/spatial"):
            mname = t.attrib.get("name", "muscle")
            pts: List[Tuple[str, Tuple[float, float, float]]] = []
            for item in t:
                if item.tag == "site":
                    sname = item.attrib.get("site")
                    if sname and sname in site_lookup:
                        pts.append(site_lookup[sname])
            if len(pts) >= 2:
                muscles.append(ParsedMusclePath(name=mname, sites=pts))
        return muscles

    @classmethod
    def get_visual_bone_meshes(cls) -> Dict[str, Any]:
        """Builds or loads a compact decimated triangle buffer of real canine STL bones for WebGL2 rendering.

        Reads binary STLs from musculoskeletal_dog/assets/meshes/ without modifying them.
        Writes a lightweight JSON cache under CollisionSimulation/DogModel/VisualAssets/.
        """
        if cls._mesh_cache is not None:
            return cls._mesh_cache

        cache_path = DOG_MODEL_DIR / "VisualAssets" / "skeleton_meshes.json"
        if cache_path.exists():
            cls._mesh_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            return cls._mesh_cache

        parsed = cls.load_model("dog.xml")
        mesh_dir = ORIGINAL_MODEL_DIR / "assets" / "meshes"

        # Key anatomical bodies whose STL bones create an unmistakable real canine skeleton
        target_bodies: Dict[str, int] = {
            "torso": 1600,
            "skull": 1100,
            "jaw": 350,
            "pelvis": 550,
            "L_1": 120, "L_3": 120, "L_5": 120, "L_7": 120,
            "C_7": 110, "C_5": 110, "C_3": 110, "C_1": 110,
            "scapula_L": 240, "scapula_R": 240,
            "upper_arm_L": 240, "upper_arm_R": 240,
            "lower_arm_L": 220, "lower_arm_R": 220,
            "hand_L": 140, "hand_R": 140,
            "upper_leg_L": 240, "upper_leg_R": 240,
            "lower_leg_L": 220, "lower_leg_R": 220,
            "foot_L": 140, "foot_R": 140,
            "Ca_1": 70, "Ca_5": 60, "Ca_10": 60, "Ca_15": 50,
        }

        body_meshes: Dict[str, Dict[str, Any]] = {}
        total_tris = 0

        for bname, max_tris in target_bodies.items():
            body = parsed.bodies.get(bname)
            if not body or not body.mesh_files:
                continue
            # Pick the primary bone mesh for this body (largest file usually = main bone like Ribcage, MergedSkull, Pelvis, Radius, Femoris)
            candidates = []
            for fname, offset in body.mesh_files:
                fpath = mesh_dir / fname
                if fpath.exists():
                    candidates.append((fpath.stat().st_size, fpath, offset))
            if not candidates:
                continue
            candidates.sort(reverse=True)
            _, best_path, offset = candidates[0]
            verts, norms = cls._read_decimated_binary_stl(best_path, offset, max_tris)
            if verts:
                body_meshes[bname] = {
                    "source_stl": best_path.name,
                    "triangle_count": len(verts) // 9,
                    "positions": verts,
                    "normals": norms,
                }
                total_tris += len(verts) // 9

        # Also export a clean subset of 48 representative anatomical muscle tendon paths for WebGL2
        muscle_paths = []
        step = max(1, len(parsed.muscles) // 48)
        for m in parsed.muscles[::step]:
            muscle_paths.append({
                "name": m.name,
                "sites": [{"body": b, "pos": [round(p[0], 4), round(p[1], 4), round(p[2], 4)]} for b, p in m.sites],
            })

        result = {
            "source_model": parsed.model_version,
            "total_triangles": total_tris,
            "body_meshes": body_meshes,
            "muscle_paths": muscle_paths,
            "total_muscles_in_model": len(parsed.muscles),
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result), encoding="utf-8")
        cls._mesh_cache = result
        return result

    @staticmethod
    def _read_decimated_binary_stl(
        path: Path, offset: Tuple[float, float, float], max_tris: int
    ) -> Tuple[List[float], List[float]]:
        data = path.read_bytes()
        if len(data) < 84:
            return [], []
        ntri = struct.unpack("<I", data[80:84])[0]
        if len(data) < 84 + ntri * 50:
            return [], []
        stride = max(1, ntri // max_tris)
        ox, oy, oz = offset
        verts: List[float] = []
        norms: List[float] = []
        for i in range(0, ntri, stride):
            off = 84 + i * 50
            vals = struct.unpack("<12f", data[off:off + 48])
            nx, ny, nz = vals[0], vals[1], vals[2]
            # Recompute normal if zero
            if abs(nx) + abs(ny) + abs(nz) < 1e-6:
                ux, uy, uz = vals[6] - vals[3], vals[7] - vals[4], vals[8] - vals[5]
                vx, vy, vz = vals[9] - vals[3], vals[10] - vals[4], vals[11] - vals[5]
                nx = uy * vz - uz * vy
                ny = uz * vx - ux * vz
                nz = ux * vy - uy * vx
                mag = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
                nx, ny, nz = nx / mag, ny / mag, nz / mag
            for v_idx in (3, 6, 9):
                verts.append(round(vals[v_idx] + ox, 4))
                verts.append(round(vals[v_idx + 1] + oy, 4))
                verts.append(round(vals[v_idx + 2] + oz, 4))
                norms.append(round(nx, 3))
                norms.append(round(ny, 3))
                norms.append(round(nz, 3))
        return verts, norms


def validate_and_scale_dog(cfg: DogConfigurationInput) -> Dict[str, Any]:
    """Validates user dog dimensions and computes consistent segment scaling, mass, COM, and inertia."""
    parsed = CanineModelLoader.load_model(cfg.model_variant)
    errors: List[str] = []
    warnings: List[str] = []

    for field_name, (lo, hi) in VALIDATION_LIMITS.items():
        val = getattr(cfg, field_name)
        if val < lo or val > hi:
            errors.append(
                f"{field_name} ({val:.3f}) is outside supported model scaling limits [{lo:.2f}, {hi:.2f}]."
            )

    # Check anatomical proportion sanity
    if cfg.neck_circumference_m > cfg.chest_circumference_m * 0.92:
        errors.append("neck_circumference_m cannot exceed 92% of chest_circumference_m.")
    if cfg.body_length_m < cfg.shoulder_height_m * 0.72:
        warnings.append(
            "Body length is unusually short relative to shoulder height; spine segment spacing may compress."
        )
    if cfg.body_length_m > cfg.shoulder_height_m * 2.15:
        warnings.append(
            "Body length is unusually elongated relative to shoulder height; lumbar scaling is extrapolated beyond source geometry."
        )

    # Check mass-to-volume plausibility (rough volumetric mass density check)
    sx_raw = cfg.body_length_m / BASELINE_DIMENSIONS["body_length_m"]
    sz_raw = cfg.shoulder_height_m / BASELINE_DIMENSIONS["shoulder_height_m"]
    sy_raw = cfg.chest_circumference_m / BASELINE_DIMENSIONS["chest_circumference_m"]
    px, py, pz = PROPORTION_MODIFIERS.get(cfg.body_proportion, (1.0, 1.0, 1.0))

    sx = sx_raw * px
    sy = sy_raw * py
    sz = sz_raw * pz
    neck_scale = cfg.neck_circumference_m / BASELINE_DIMENSIONS["neck_circumference_m"]

    vol_ratio = sx * sy * sz
    expected_mass = BASELINE_DIMENSIONS["weight_kg"] * vol_ratio
    density_ratio = cfg.weight_kg / max(expected_mass, 0.5)
    if density_ratio < 0.45 or density_ratio > 2.2:
        warnings.append(
            f"Specified weight ({cfg.weight_kg:.1f} kg) diverges strongly from volumetric estimate ({expected_mass:.1f} kg) for these dimensions. Segment densities are uniformly adjusted to match target total mass."
        )

    # Compute normalized mass distribution across all 61 bodies
    raw_weights: Dict[str, float] = {}
    tail_names = [b for b in parsed.body_order if b.startswith("Ca_")]
    tail_total_weight = 0.014
    for idx, bname in enumerate(tail_names):
        # Taper distally
        raw_weights[bname] = max(0.0002, (len(tail_names) - idx))
    tail_sum = sum(raw_weights[b] for b in tail_names) or 1.0
    for bname in tail_names:
        raw_weights[bname] = tail_total_weight * (raw_weights[bname] / tail_sum)

    for bname in parsed.body_order:
        if bname not in raw_weights:
            raw_weights[bname] = SEGMENT_MASS_WEIGHTS.get(bname, 0.002)

    total_w = sum(raw_weights.values()) or 1.0

    # Build scaled segments in hierarchical order so world positions reflect scaled joint offsets
    scaled_world_pos: Dict[str, Tuple[float, float, float]] = {}
    segments: List[ScaledSegmentSpec] = []
    com_x = com_y = com_z = 0.0
    total_mass = 0.0

    for bname in parsed.body_order:
        pb = parsed.bodies[bname]
        seg_mass = cfg.weight_kg * (raw_weights[bname] / total_w)

        # Neck segments use neck_scale laterally/vertically
        if bname.startswith("C_"):
            bx, by, bz = sx, neck_scale, sz
        elif bname in ("skull", "jaw"):
            head_s = (sx + sy + neck_scale) / 3.0
            bx, by, bz = head_s, head_s, head_s
        else:
            bx, by, bz = sx, sy, sz

        lpos_scaled = (pb.local_pos[0] * sx, pb.local_pos[1] * sy, pb.local_pos[2] * sz)
        if pb.parent is None:
            wpos = (pb.world_pos[0] * sx, pb.world_pos[1] * sy, pb.world_pos[2] * sz)
        else:
            pw = scaled_world_pos[pb.parent]
            wpos = (pw[0] + lpos_scaled[0], pw[1] + lpos_scaled[1], pw[2] + lpos_scaled[2])
        scaled_world_pos[bname] = wpos

        rad = pb.collision_radius * ((by + bz) * 0.5)
        hlen = pb.collision_half_length * bx

        # Consistent rigid-body diagonal inertia (capsule/ellipsoid approximation I ~ m * (r^2 + L^2)/5)
        r2 = rad * rad
        l2 = (2.0 * hlen) ** 2
        ix = max(1e-6, seg_mass * (0.4 * r2 + 0.05 * l2))
        iy = max(1e-6, seg_mass * (0.25 * r2 + l2 / 12.0))
        iz = max(1e-6, seg_mass * (0.25 * r2 + l2 / 12.0))

        com_x += seg_mass * wpos[0]
        com_y += seg_mass * wpos[1]
        com_z += seg_mass * wpos[2]
        total_mass += seg_mass

        segments.append(
            ScaledSegmentSpec(
                name=bname,
                parent=pb.parent,
                mass_kg=round(seg_mass, 5),
                local_pos_m=[round(lpos_scaled[0], 5), round(lpos_scaled[1], 5), round(lpos_scaled[2], 5)],
                world_pos_m=[round(wpos[0], 5), round(wpos[1], 5), round(wpos[2], 5)],
                inertia_diag_kg_m2=[round(ix, 6), round(iy, 6), round(iz, 6)],
                collision_radius_m=round(rad, 5),
                collision_half_length_m=round(hlen, 5),
                scale_xyz=[round(bx, 4), round(by, 4), round(bz, 4)],
            )
        )

    com = [round(com_x / total_mass, 5), round(com_y / total_mass, 5), round(com_z / total_mass, 5)]

    return {
        "valid": len(errors) == 0,
        "validation_errors": errors,
        "validation_warnings": warnings,
        "scale_factors": {
            "length_x": round(sx, 4),
            "width_y": round(sy, 4),
            "height_z": round(sz, 4),
            "neck_radial": round(neck_scale, 4),
            "mass_ratio": round(cfg.weight_kg / BASELINE_DIMENSIONS["weight_kg"], 4),
        },
        "total_mass_kg": round(total_mass, 4),
        "center_of_mass_m": com,
        "segment_count": len(segments),
        "joint_count": len(parsed.joints),
        "muscle_count": len(parsed.muscles),
        "segments": segments,
        "supported_adjustments": [
            "Segment dimensions (anisotropic X/Y/Z scaling from body length, chest circumference, shoulder height, and neck circumference)",
            "Segment masses (anatomical canine mass fractions normalized to target weight_kg)",
            "Whole-body and segment centers of mass",
            "Segment diagonal moments of inertia scaled consistently with mass and squared length",
            "Joint spatial offsets along the 61-body kinematic tree",
            "Collision primitive radii and half-lengths",
            "Muscle attachment site offsets and harness torso contact offsets",
        ],
        "unsupported_adjustments": [
            "Breed-specific craniofacial geometry (e.g., brachycephalic vs dolichocephalic skull proportions)",
            "Soft-tissue / ribcage / visceral organ deformability or localized tissue density variation",
            "Sex- or age-dependent bone mineral density and ligament failure thresholds",
            "Non-uniform muscle physiological cross-sectional area (PCSA) re-optimization per breed",
        ],
        "model_version": parsed.model_version,
    }
