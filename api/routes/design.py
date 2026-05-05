"""Design endpoint."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi import APIRouter, HTTPException

from api.schemas.design_request import DesignRequest
from api.schemas.design_response import DesignResponse
from celery.inference.design_engine import DesignEngine
from celery.inference.package_assembler import package_to_dict
from celery.models.encoders.cell_state_fusion import CELL_TYPE_REGISTRY
from celery.models.xeno_architect import XenoArchitect

router = APIRouter(prefix="/design", tags=["design"])


@router.post("", response_model=DesignResponse)
def post_design(body: DesignRequest) -> DesignResponse:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = body.checkpoint or "checkpoints/best_model.pt"
    n_genes = body.n_genes
    p = Path(ckpt_path)
    if p.is_file():
        try:
            ck = torch.load(p, map_location=device, weights_only=False)
        except TypeError:
            ck = torch.load(p, map_location=device)
        if "n_genes" in ck:
            n_genes = int(ck["n_genes"])
    else:
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {ckpt_path}")

    model = XenoArchitect(
        n_genes=n_genes,
        latent_dim=64,
        condition_dim=64,
        n_generator_heads=2,
        n_generator_layers=2,
        n_discriminator_heads=2,
        n_discriminator_layers=2,
        device=device,
    )
    engine = DesignEngine(model, checkpoint_path=ckpt_path, device=device)

    # Build conditioning vector from raw component tensors via the model's encoder.
    scrna_emb = torch.tensor([body.scrna_embedding], dtype=torch.float32, device=device)
    prot_emb = torch.tensor([body.proteomics_embedding], dtype=torch.float32, device=device)
    telo = torch.tensor([body.telomere_features], dtype=torch.float32, device=device)
    onco = torch.tensor([body.oncogenic_score], dtype=torch.float32, device=device)
    cell_type_id = CELL_TYPE_REGISTRY.get(body.cell_type.lower(), CELL_TYPE_REGISTRY["generic"])
    cell_type_tensor = torch.tensor([cell_type_id], dtype=torch.long, device=device)

    model.eval()
    with torch.no_grad():
        fusion = model.cell_state_encoder(
            scrna_embedding=scrna_emb,
            proteomics_embedding=prot_emb,
            telomere_features=telo,
            cell_type_ids=cell_type_tensor,
            oncogenic_score=onco,
        )
    cond_vec = fusion["conditioning_vector"]

    packages = engine.design(
        cell_type=body.cell_type,
        conditioning_data={"conditioning_vector": cond_vec},
        n_candidates=body.n_candidates,
        temperature=body.temperature,
        top_p=body.top_p,
        min_safety_score=body.min_safety_score,
        max_oncogenic_probability=body.max_oncogenic_probability,
    )
    return DesignResponse(designs=[package_to_dict(p) for p in packages], n_returned=len(packages))
