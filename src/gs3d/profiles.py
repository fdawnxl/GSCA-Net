from dataclasses import dataclass, field


@dataclass(frozen=True)
class TrainProfile:
    name: str
    iters: int
    width: int
    n_views: int
    init_points: int
    sh_degree: int
    lambda_dssim: float
    lambda_opa: float
    reset_every: int
    prune_opa: float
    prune_scale3d: float
    refine_start_iter: int
    refine_stop_iter: int
    min_elevation_deg: float | None = None


@dataclass(frozen=True)
class DerivedProfile:
    """Derived from a finished variant of the same model instead of being trained."""

    name: str
    base: str
    operation: str
    params: dict = field(default_factory=dict)


TRAIN_PROFILES = {
    p.name: p
    for p in [
        TrainProfile(
            name="clean",
            iters=30000,
            width=800,
            n_views=160,
            init_points=100000,
            sh_degree=3,
            lambda_dssim=0.2,
            lambda_opa=0.0,
            reset_every=3000,
            prune_opa=0.005,
            prune_scale3d=0.1,
            refine_start_iter=500,
            refine_stop_iter=15000,
        ),
        TrainProfile(
            name="early-stop",
            iters=3000,
            width=800,
            n_views=160,
            init_points=100000,
            sh_degree=3,
            lambda_dssim=0.2,
            lambda_opa=0.0,
            reset_every=1500,
            prune_opa=0.005,
            prune_scale3d=0.1,
            refine_start_iter=500,
            refine_stop_iter=2500,
        ),
        TrainProfile(
            name="few-view",
            iters=30000,
            width=800,
            n_views=20,
            init_points=10000,
            sh_degree=3,
            lambda_dssim=0.2,
            lambda_opa=0.0,
            reset_every=3000,
            prune_opa=0.005,
            prune_scale3d=0.1,
            refine_start_iter=500,
            refine_stop_iter=15000,
        ),
        TrainProfile(
            name="no-bottom",
            iters=30000,
            width=800,
            n_views=160,
            init_points=100000,
            sh_degree=3,
            lambda_dssim=0.2,
            lambda_opa=0.0,
            reset_every=3000,
            prune_opa=0.005,
            prune_scale3d=0.1,
            refine_start_iter=500,
            refine_stop_iter=15000,
            min_elevation_deg=10.0,
        ),
        TrainProfile(
            name="low-res",
            iters=30000,
            width=400,
            n_views=160,
            init_points=100000,
            sh_degree=3,
            lambda_dssim=0.2,
            lambda_opa=0.0,
            reset_every=3000,
            prune_opa=0.005,
            prune_scale3d=0.1,
            refine_start_iter=500,
            refine_stop_iter=15000,
        ),
    ]
}

DERIVED_PROFILES = {
    p.name: p
    for p in [
        DerivedProfile(
            name="noisy",
            base="clean",
            operation="jitter",
            params={"noise_sigma": 0.008, "scale_bloat": 0.15, "fraction": 0.3},
        ),
        DerivedProfile(
            name="floaters",
            base="clean",
            operation="floaters",
            params={
                "blobs": (2, 5),
                "blob_fraction": (0.004, 0.015),
                "blob_radius": (0.02, 0.06),
                "blob_distance": (0.03, 0.15),
                "haze_fraction": 0.05,
                "haze_distance": 0.015,
            },
        ),
        DerivedProfile(
            name="holes",
            base="clean",
            operation="holes",
            params={"holes": (2, 4), "radius": (0.06, 0.14)},
        ),
    ]
}
