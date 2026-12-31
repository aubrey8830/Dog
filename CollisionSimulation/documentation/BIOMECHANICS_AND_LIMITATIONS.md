# Canine Model Integration, Biomechanics & Known Limitations

## 1. Original Model Audit (`MusculoskeletalDog`)

Source: `https://github.com/vittorione94/MusculoskeletalDog` (mounted read-only at `../../musculoskeletal_dog/`).

| Model File | Bodies | Joints | Actuators | Tendons | Beta Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `dog.xml` | 61 | 147 XML / 73 hinge | 38 torque | 8 fixed | **Primary beta baseline** — stable implicit dynamics, full collision primitives |
| `dog_muscles_Sigmoid.xml` | 61 | 104 | 127 muscle | 127 spatial | **Anatomical muscle path reference** (647 body-local sites extracted for 3D muscle visualization & future Hill-type control) |
| `dog_muscles_Millard.xml` | 61 | 104 | 127 muscle | 127 spatial | Available for specialized MuJoCo studies; sensitive under high-g impulsive impact pulses |

## 2. Biomechanical Scaling Implementation

`backend/app/biomechanics/dog_model.py` separates user configuration from the read-only source XML and consistently updates:
- Anisotropic segment scaling (`sx` from body length, `sy` from chest circumference, `sz` from shoulder height, radial `neck_scale` from neck circumference, modulated by body proportions).
- Segment masses normalized across all 61 bodies so total mass equals configured `weight_kg`.
- Whole-body and segment centers of mass.
- Segment diagonal moments of inertia scaled proportionally to `m * L^2`.
- Hierarchical joint spatial offsets, collision primitive radii/half-lengths, muscle site offsets, and harness torso contact offsets.

Out-of-bounds dimensions (e.g., weight outside `3–65 kg`, length outside `0.30–1.30 m`, or neck circumference > 92% of chest circumference) are rejected before simulation.

## 3. Provenance Classification

Every numerical metric displayed in the UI or exported in CSV/JSON is explicitly tagged as one of:
- **SIMULATED (`directly_simulated`)**: Directly integrated by the physics solver (e.g., COM displacement, harness strap tension, interior contact forces, joint angles).
- **CALCULATED (`calculated`)**: Mathematically derived from simulated states (e.g., peak/average acceleration, joint moments).
- **ESTIMATED (`estimated`)**: Simplified engineering approximation not experimentally calibrated (e.g., aggregate muscle bracing force index, relative dog-harness slippage).
- **NOT MODELED (`not_supported`)**: Explicitly flagged as unavailable (e.g., thoracic organ injury risk, bone fracture prediction).

## 4. Known Limitations

1. **Not a Validated Crash Dummy**: `MusculoskeletalDog` was created for canine locomotion control, not automotive crash biofidelity.
2. **Rigid-Body Skeleton**: Ribcage deflection, lung/organ inertia, soft-tissue compression, skin shear, ligament failure, and skeletal fracture are not modeled.
3. **Prescribed Collision Pulse**: Vehicle deceleration is applied as an idealized half-sine, trapezoidal, or constant pulse rather than full structural vehicle crush dynamics.
4. **Simplified Restraint Webbing**: Harnesses use unilateral tension-only spring-damper straps and rigid attachment offsets rather than nonlinear fabric webbing friction, buckle slip, or strap tearing.
5. **Simplified Active Bracing**: Active mode scales joint bracing stiffness/damping via a time-profiled activation curve rather than closed-loop 127-muscle neuromuscular feedback.
