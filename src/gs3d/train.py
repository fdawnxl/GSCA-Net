import math

import numpy as np
import torch
import torch.nn.functional as F

from common.splat_ply import SH_C0

from .profiles import TrainProfile


PARAM_NAMES = ("means", "scales", "quats", "opacities", "colors")


def inverse_sigmoid(p: float) -> float:
    return math.log(p / (1.0 - p))


def split_views(n_views: int) -> tuple[list[int], list[int]]:
    """Indices of training and held-out views."""
    return [i for i in range(n_views) if i % 10 != 0], [i for i in range(n_views) if i % 10 == 0]


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    # permuted HWC images send grouped conv2d down a path about 5x slower
    img1, img2 = img1.contiguous(), img2.contiguous()
    coords = torch.arange(window_size, dtype=torch.float32, device=img1.device) - window_size // 2
    g = torch.exp(-(coords**2) / (2.0 * 1.5**2))
    window_1d = g / g.sum()
    window_2d = (window_1d[:, None] * window_1d[None, :]).expand(3, 1, window_size, window_size).contiguous()
    pad = window_size // 2
    mu1 = F.conv2d(img1, window_2d, padding=pad, groups=3)
    mu2 = F.conv2d(img2, window_2d, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window_2d, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window_2d, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window_2d, padding=pad, groups=3) - mu12
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    return score.mean()


def psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target).item()
    return float("inf") if mse <= 0 else -10.0 * math.log10(mse)


def init_params(points: np.ndarray, colors: np.ndarray, area_per_point: float) -> dict:
    device = "cuda"
    n = len(points)
    shs = torch.zeros((n, 16, 3), device=device)
    shs[:, 0, :] = torch.from_numpy((colors - 0.5) / SH_C0).to(device)
    return {
        "means": torch.nn.Parameter(torch.from_numpy(points).to(device)),
        "scales": torch.nn.Parameter(
            torch.full((n, 3), math.log(math.sqrt(area_per_point) * 0.6), device=device)
        ),
        "quats": torch.nn.Parameter(
            torch.cat([torch.ones((n, 1), device=device), torch.zeros((n, 3), device=device)], dim=1)
        ),
        "opacities": torch.nn.Parameter(torch.full((n,), inverse_sigmoid(0.1), device=device)),
        "colors": torch.nn.Parameter(shs),
    }


def make_optimizers(params: dict) -> dict:
    from gsplat import SelectiveAdam

    lrs = {"means": 1.6e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
    return {
        name: SelectiveAdam([{"params": [params[name]], "lr": lr}], eps=1e-15, betas=(0.9, 0.999))
        for name, lr in lrs.items()
    }


def train_gaussians(
    images: np.ndarray,
    viewmats: np.ndarray,
    Ks: np.ndarray,
    width: int,
    points: np.ndarray,
    colors: np.ndarray,
    area_per_point: float,
    profile: TrainProfile,
    seed: int,
) -> dict:
    from gsplat import DefaultStrategy, rasterization
    from gsplat.strategy.ops import reset_opa

    device = "cuda"
    torch.manual_seed(seed)
    n_views = len(images)
    train_idx, eval_idx = split_views(n_views)
    order = list(np.random.RandomState(seed).permutation(train_idx))

    params = init_params(points, colors, area_per_point)
    optimizers = make_optimizers(params)
    strategy = DefaultStrategy(
        prune_opa=profile.prune_opa,
        prune_scale3d=profile.prune_scale3d,
        refine_start_iter=profile.refine_start_iter,
        refine_stop_iter=profile.refine_stop_iter,
        reset_every=profile.reset_every,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()

    viewmats_t = torch.from_numpy(viewmats.astype(np.float32)).to(device)
    Ks_t = torch.from_numpy(Ks.astype(np.float32)).to(device)
    backgrounds = torch.ones(1, 3, device=device)  # GT renders use white background
    lr_init, lr_final = 1.6e-4, 1.6e-6

    for step in range(profile.iters):
        lr = lr_init * (lr_final / lr_init) ** (step / max(1, profile.iters))
        optimizers["means"].param_groups[0]["lr"] = lr
        idx = order[step % len(order)]
        target = torch.from_numpy(images[idx]).to(device)

        sh_degree = min(profile.sh_degree, step // 1000)
        rendered, _, info = rasterization(
            params["means"],
            F.normalize(params["quats"], dim=-1),
            torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]),
            params["colors"],
            viewmats_t[idx : idx + 1],
            Ks_t[idx : idx + 1],
            width,
            width,
            sh_degree=sh_degree,
            backgrounds=backgrounds,
            packed=False,
        )
        strategy.step_pre_backward(params, optimizers, state, step, info)

        pred = rendered[0]
        l1 = F.l1_loss(pred, target)
        loss = (1.0 - profile.lambda_dssim) * l1 + profile.lambda_dssim * (
            1.0 - ssim(pred.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None])
        )
        if profile.lambda_opa > 0:
            loss = loss + profile.lambda_opa * torch.sigmoid(params["opacities"]).mean()
        loss.backward()

        visibility = (info["radii"] > 0).all(-1).any(0)
        for opt in optimizers.values():
            opt.step(visibility)
            opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)

        # gsplat 1.5.3 built-in reset trigger never fires (operator precedence bug upstream); like the original
        # 3DGS, reset only while pruning is active, otherwise faded gaussians are neither recovered nor removed
        if 0 < step < profile.refine_stop_iter and step % profile.reset_every == 0:
            reset_opa(params=params, optimizers=optimizers, state=state, value=profile.prune_opa * 2.0)

    metrics = evaluate(params, images, viewmats_t, Ks_t, width, eval_idx, profile.sh_degree)
    result = {k: v.detach().cpu().numpy() for k, v in params.items()}
    result["metrics_pre_filter"] = metrics
    result["train_size"] = len(train_idx)
    result["eval_size"] = len(eval_idx)
    result["eval_idx"] = eval_idx
    return result


def evaluate(params: dict, images: np.ndarray, viewmats_t, Ks_t, width: int, eval_idx: list, sh_degree: int) -> dict:
    from gsplat import rasterization

    psnrs, ssims = [], []
    backgrounds = torch.ones(1, 3, device=viewmats_t.device)
    with torch.no_grad():
        for idx in eval_idx:
            target = torch.from_numpy(images[idx]).to(viewmats_t.device)
            rendered, _, _ = rasterization(
                params["means"],
                F.normalize(params["quats"], dim=-1),
                torch.exp(params["scales"]),
                torch.sigmoid(params["opacities"]),
                params["colors"],
                viewmats_t[idx : idx + 1],
                Ks_t[idx : idx + 1],
                width,
                width,
                sh_degree=sh_degree,
                backgrounds=backgrounds,
                packed=False,
            )
            pred = rendered[0]
            psnrs.append(psnr(pred, target))
            ssims.append(ssim(pred.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]).item())
    return {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims))}


def evaluate_arrays(
    params: dict, images: np.ndarray, viewmats: np.ndarray, Ks: np.ndarray, width: int, eval_idx: list, sh_degree: int
) -> dict:
    device = "cuda"
    torch_params = {
        k: torch.from_numpy(np.ascontiguousarray(params[k])).to(device)
        for k in PARAM_NAMES
    }
    viewmats_t = torch.from_numpy(viewmats.astype(np.float32)).to(device)
    Ks_t = torch.from_numpy(Ks.astype(np.float32)).to(device)
    return evaluate(torch_params, images, viewmats_t, Ks_t, width, eval_idx, sh_degree)
