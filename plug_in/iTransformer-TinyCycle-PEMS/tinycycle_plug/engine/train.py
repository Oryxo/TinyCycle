"""Optimize the shared phase transition and save training checkpoints."""
import math

import torch
from torch.nn import functional as F

from ..models import Model
from ..settings import SEED, STAGES
from .evaluate import amp, calibrate


def fit(config, data, a, b, folder, stage, previous=None):
    stop, factor, validation_origins = STAGES[stage]
    torch.manual_seed(SEED)
    rng = torch.Generator(device=data.device).manual_seed(SEED)
    model = Model(config).to(data.device)
    opt = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'], fused=True)
    start = 0
    if previous is not None:
        start = previous['steps']
        model.load_state_dict(torch.load(folder / previous['checkpoint'], map_location='cpu', weights_only=True))
        resume = torch.load(folder / f'optimizer{start}.pt', map_location='cpu', weights_only=True)
        opt.load_state_dict(resume['optimizer'])
        rng.set_state(resume['rng'])
    opt.param_groups[0]['lr'] = config['lr'] * factor
    lags = config['period'] * torch.arange(1, config['lookback']//config['period']+1, device=data.device)
    prefix = F.pad(data[:a].cumsum(0), (0, 0, 1, 0))
    batch = 96 if data.shape[-1] <= 400 else 64
    total = torch.zeros((), device=data.device)
    model.train()
    for _ in range(start, stop):
        ids = torch.randint(config['lookback'], a, (batch,), generator=rng, device=data.device)
        x = data[ids[:, None]-lags].transpose(1, 2)
        center = (prefix[ids]-prefix[ids-config['lookback']])/config['lookback']
        y = data[ids]
        opt.zero_grad(set_to_none=True)
        with amp():
            loss = (model.fit_phase(x, center)-y).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        total += loss.detach()
    train_mse = float(total/(stop-start))
    if not math.isfinite(train_mse):
        raise FloatingPointError('Nonfinite training MSE')
    validation = calibrate(model, data, a+96, b, validation_origins)
    checkpoint = folder / f'step{stop}.pt'
    torch.save(model.state_dict(), checkpoint)
    if stage < len(STAGES) - 1:
        torch.save({'optimizer': opt.state_dict(), 'rng': rng.get_state()}, folder / f'optimizer{stop}.pt')
    return dict(config=config, steps=stop, train_mse=train_mse, validation=validation,
                validation_origins=validation_origins, checkpoint=checkpoint.name)
