import torch

from sakura.augment import augment_batch, dihedral_maps


def test_identity_map():
    f, p, o = dihedral_maps(9, 9, 0)
    assert torch.equal(f, torch.arange(361))
    assert torch.equal(p, torch.arange(362))
    assert torch.equal(o, torch.arange(361))


def test_rotation_maps_point():
    f, p, _ = dihedral_maps(9, 9, 4)
    # source (2,3); after clockwise rotation -> (5,2)
    src = 3 * 19 + 2
    dst = 2 * 19 + 5
    assert int(f[dst]) == src
    assert int(p[dst]) == src


def test_augment_batch_preserves_mass():
    torch.manual_seed(0)
    b = 4
    feat = torch.zeros(b, 15, 19, 19)
    pol = torch.zeros(b, 362)
    own = torch.zeros(b, 361)
    feat[:, 1, 2, 3] = 1.0
    pol[:, 3 * 19 + 2] = 1.0
    own[:, 3 * 19 + 2] = 1.0
    bw = torch.tensor([9, 9, 13, 13])
    bh = torch.tensor([9, 9, 13, 9])
    f2, p2, o2, op2 = augment_batch(feat, pol, own, bw, bh, pol)
    assert torch.allclose(f2.sum(dim=(1, 2, 3)), torch.ones(b))
    assert torch.allclose(p2.sum(dim=1), torch.ones(b))
    assert torch.allclose(o2.sum(dim=1), torch.ones(b))
    assert torch.allclose(p2, op2)
    for i in range(b):
        n = int(bw[i])
        mask = torch.zeros(362, dtype=torch.bool)
        for y in range(int(bh[i])):
            mask[y * 19 : y * 19 + n] = True
        assert float(p2[i, mask].sum()) == 1.0
