"""tests/test_psyche.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from daeg.psyche import PsycheHypernetwork, PsycheConfig, PsycheCallback


def test_step_returns_keys():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    r = p.step()
    for key in ['state', 'thought', 'consciousness', 'emotion', 'hamiltonian']:
        assert key in r


def test_consciousness_type():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    for _ in range(10):
        r = p.step()
    assert isinstance(r['consciousness'], float)


def test_emotion_keys():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    r = p.step(stimulus=np.random.randn(8))
    for k in ['valence', 'arousal', 'drive']:
        assert k in r['emotion']


def test_daeg_confidence_range():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    for _ in range(20):
        p.step()
    c = p.daeg_confidence()
    assert 0.0 < c <= 1.0


def test_daeg_state_signal_valid():
    p = PsycheHypernetwork(PsycheConfig(dim=8))
    valid = {"PRIDE","OVER","FOOL","UNCERT","BALANCE","LEARN"}
    for _ in range(30):
        p.step()
    assert p.daeg_state_signal() in valid


def test_g_daeg_integration():
    p = PsycheHypernetwork(PsycheConfig(dim=8, daeg_integration=True))
    r = p.step(g_daeg=0.5)
    assert r['g_daeg'] == 0.5


def test_no_nan():
    p = PsycheHypernetwork(PsycheConfig(dim=16))
    for i in range(100):
        stim = np.random.randn(16) if i % 3 == 0 else None
        r = p.step(stimulus=stim)
    assert not np.isnan(r['state']).any()
    assert not np.isnan(r['thought']).any()


class MockOptimizer:
    g_daeg = 0.7


def test_callback_step():
    psyche    = PsycheHypernetwork(PsycheConfig(dim=8))
    optimizer = MockOptimizer()
    callback  = PsycheCallback(psyche, optimizer)
    import torch
    x = torch.randn(4, 8)
    entry = callback.on_step_end(x, loss_value=0.5)
    assert 'consciousness' in entry
    assert 'daeg_state' in entry
    assert len(callback.log) == 1


def test_save_load():
    import tempfile, os
    psyche = PsycheHypernetwork(PsycheConfig(dim=8))
    for _ in range(10):
        psyche.step(stimulus=np.random.randn(8))
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
        path = f.name
    try:
        psyche.save(path)
        loaded = PsycheHypernetwork.load(path)
        assert loaded.step_count == psyche.step_count
        assert np.allclose(loaded.state, psyche.state, atol=1e-6)
        assert loaded.dim == psyche.dim
    finally:
        os.unlink(path)


def test_plot_history_keys():
    psyche = PsycheHypernetwork(PsycheConfig(dim=8))
    for _ in range(5):
        psyche.step()
    hist = psyche.plot_history()
    for key in ['steps', 'consciousness', 'valence', 'arousal', 'drive', 'hamiltonian']:
        assert key in hist
        assert len(hist[key]) == 5


def test_callback_log_grows():
    psyche    = PsycheHypernetwork(PsycheConfig(dim=6))
    optimizer = type('M', (), {'g_daeg': 0.9})()
    callback  = PsycheCallback(psyche, optimizer)
    import torch
    for _ in range(5):
        callback.on_step_end(torch.randn(4, 6), 0.3)
    assert len(callback.log) == 5
