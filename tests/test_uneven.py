import copy
import dataclasses

import pytest
import torch

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.calibrate import costs_of, save_memory


def decaying_costs(states: int = 200, seed: int = 0) -> torch.Tensor:
    """Costs `[states, 129]` that fall with the rank, at very different speeds and scales, and end at 0."""
    generator = torch.Generator().manual_seed(seed)
    speed, scale = torch.rand(states, 1, generator=generator), 10 ** (-6 * torch.rand(states, 1, generator=generator))
    return scale * (torch.exp(-speed * torch.arange(129)) - torch.exp(-speed * 128))


@pytest.mark.parametrize("average", [4, 8, 16, 40, 64])
def test_allocation_spends_the_budget_better_than_equal_ranks(average):
    cost = decaying_costs()
    columns = uneven.allocate(cost, average)
    assert set(columns.tolist()) <= {*uneven.RANKS, uneven.DENSE}
    assert columns.sum() <= average * len(cost)

    def total(columns):
        rank = torch.where(columns == uneven.DENSE, 128, columns)
        return cost.gather(1, rank[:, None]).sum()

    if average in (8, 16):
        assert columns.sum() == average * len(cost)
        assert total(columns) < 0.5 * total(torch.full_like(columns, average))
    if average == 64:
        assert total(columns) == 0


def test_allocation_is_the_best_one_for_a_few_states():
    cost = decaying_costs(states=4, seed=3)
    sizes = torch.tensor([*uneven.RANKS, uneven.DENSE])
    every = torch.cartesian_prod(*[sizes] * 4)
    every = every[every.sum(1) <= 16 * 4]
    totals = sum(cost[i][torch.where(every[:, i] == uneven.DENSE, 128, every[:, i])] for i in range(4))
    chosen = uneven.allocate(cost, 16)
    # A price per column cannot reach every combination, so the choice may be slightly worse than the best.
    assert totals[(every == chosen).all(1)].item() <= 1.5 * totals.min().item()


def test_allocation_needs_room_for_the_smallest_rank():
    with pytest.raises(ValueError, match="at least 4"):
        uneven.allocate(decaying_costs(), 3)


def test_places_fill_the_rows_without_overlap():
    layers, heads = 6, 32
    columns = uneven.allocate(decaying_costs(layers * heads), 16).view(layers, heads)
    assert columns.sum() == layers * heads * 16  # the hardest case: no room to spare
    taken = torch.zeros(layers, heads * 16)
    for (row, start), size in zip(uneven.places(columns, heads * 16).view(-1, 2).tolist(), columns.flatten().tolist()):
        assert start + size <= heads * 16
        taken[row, start : start + size] += 1
    assert (taken == 1).all()
    with pytest.raises(ValueError, match="do not fit"):
        uneven.places(columns, heads * 16 - uneven.DENSE)


def test_groups_cover_every_head_once():
    columns = torch.tensor([4, 64, 2, 4, 64, 16])
    groups = uneven.groups(columns)
    assert [g.columns for g in groups] == [2, 4, 16, 64] and [g.dense for g in groups] == [False, False, False, True]
    assert sorted(torch.cat([g.heads for g in groups]).tolist()) == list(range(6))


def test_costs_of_another_model_are_refused(tmp_path):
    torch.save({"costs": {"output": decaying_costs(12)}}, tmp_path / "costs.pt")
    assert uneven.load_columns(tmp_path / "costs.pt", 8, layers=3, heads=4).shape == (3, 4)
    with pytest.raises(ValueError, match="holds 12 states"):
        uneven.load_columns(tmp_path / "costs.pt", 8, layers=3, heads=8)


def test_merging_leaves_the_shipped_ranks_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend("scripts")
    from calibrate_ranks import merge

    shipped = (uneven.SHIPPED / "Qwen3.5-4B.pt").read_bytes()
    monkeypatch.chdir(tmp_path)
    path = uneven.calibrated_file("Qwen/Qwen3.5-4B")
    path.with_suffix("").mkdir(parents=True)
    text = {k: decaying_costs(4) for k in ("energy", "readout", "output")} | {"size": torch.ones(4), "count": 2}
    torch.save(text, path.with_suffix("") / "text-00.pt")
    merge(path)
    assert uneven.cost_file("Qwen/Qwen3.5-4B") == path and "Delete it to go back" in capsys.readouterr().out
    assert (uneven.SHIPPED / "Qwen3.5-4B.pt").read_bytes() == shipped


@pytest.mark.parametrize(
    "model, average, sizes",
    [
        ("Qwen3.5-4B", 16, {4: 238, 8: 177, 16: 264, 64: 89}),
        ("Qwen3.5-4B", 20, {4: 204, 8: 138, 16: 288, 64: 138}),
        ("Qwen3.5-9B", 16, {4: 244, 8: 156, 16: 281, 64: 87}),
        ("Qwen3.5-9B", 20, {4: 202, 8: 135, 16: 294, 64: 137}),
    ],
)
def test_ranks_of_the_served_formats(model, average, sizes):
    """Our benchmarks were run with these. Other ranks need new benchmarks."""
    columns = uneven.load_columns(uneven.SHIPPED / f"{model}.pt", average, layers=24, heads=32, period=8, rank_16=True)
    assert {size: int((columns == size).sum()) for size in columns.unique().tolist()} == sizes


@pytest.mark.parametrize(
    "model, states, sizes",
    [
        ("Qwen/Qwen3.5-27B", 48 * 48, {4: 1054, 8: 489, 16: 416, 64: 345}),
        ("Qwen/Qwen4-35B-A3B", 30 * 32, {4: 306, 8: 243, 16: 294, 64: 117}),
    ],
)
def test_ranks_of_larger_models(model, states, sizes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    columns = uneven.load_columns(uneven.cost_file(model), 16, layers=states, heads=1, period=8, rank_16=True)
    assert {size: int((columns == size).sum()) for size in columns.unique().tolist()} == sizes


def test_ranks_of_glm(tmp_path, monkeypatch):
    """The ones measured on HMMT, on four GPUs that each chose for 16 heads. Found by the model's name."""
    monkeypatch.chdir(tmp_path)
    cost = torch.load(uneven.cost_file("zai-org/GLM-5.3-Flash"), weights_only=True)["costs"]["output"].view(34, 64, -1)
    ranks = uneven.ranks_for(8, True)
    parts = [uneven.allocate(part.flatten(0, 1), 16, ranks, most_dense=34 * 4) for part in cost.split(16, dim=1)]
    columns = torch.cat(parts)
    assert {size: int((columns == size).sum()) for size in columns.unique().tolist()} == {4: 546, 8: 561, 16: 839, 64: 230}


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "/models/Qwen3.5-9B/"])
@pytest.mark.parametrize("period", [1, 8])
def test_shipped_costs(model, period, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # no calibration of our own here
    columns = uneven.load_columns(uneven.cost_file(model), 16, layers=24, heads=32, period=period)
    assert 0.99 * 16 * 24 * 32 < columns.sum() <= 16 * 24 * 32
    own = tmp_path / "artifacts/ranks/Qwen3.5-4B.pt"
    own.parent.mkdir(parents=True)
    own.touch()
    assert uneven.cost_file("Qwen/Qwen3.5-4B").resolve() == own
    with pytest.raises(FileNotFoundError, match="lowrank_qwen.calibrate"):
        uneven.cost_file("Qwen/Qwen3.5-0.8B")
    assert uneven.calibrated_file("Qwen/Qwen3.5-0.8B").resolve() == own.with_name("Qwen3.5-0.8B.pt")


def test_costs_of_a_text(tiny_model):
    """The measured costs: 0 at full rank, falling with the rank, and the same if layers are computed twice to save memory."""
    model, tokens = copy.deepcopy(tiny_model).requires_grad_(False), torch.randint(0, 200, (48,))
    results = []
    for prepare in (lambda model: None, save_memory):
        prepare(model)
        torch.manual_seed(0)  # the tokens drawn from the model
        results.append(costs_of(model, tokens, every=8, draws=3))
    assert results[0]["count"] == 5  # after token 48 nothing is read
    for name in ("energy", "readout", "output"):
        assert results[0][name].shape == (3, 4, 17) and (results[0][name][..., 0] > 0).all()
        assert (results[0][name][..., -1] == 0).all()
        assert torch.allclose(results[1][name], results[0][name], rtol=1e-4)
    assert (results[0]["energy"].diff(dim=-1) <= 1e-12).all()


def test_configuration_names():
    config = AdaptiveState.parse("adaptive-u16-bf16")
    assert config == AdaptiveState(16, "weakest", torch.bfloat16, uneven=True)
    assert config.name == "adaptive-u16-bf16" and config.repairs_in_turn
    assert config.state_bytes(24, 32, 128, 128) == AdaptiveState(16, "weakest", torch.bfloat16).state_bytes(
        24, 32, 128, 128
    )
    assert AdaptiveState.parse("adaptive-u12").columns == 12  # an average need not be a power of two
    with pytest.raises(ValueError, match="only built for"):
        AdaptiveState.parse("adaptive-u16-rotate")


def test_rank_16_every_8_tokens_has_to_be_asked_for(tmp_path):
    plain, larger = (AdaptiveState.parse(f"adaptive-u12-int8-w8{end}") for end in ("", "-r16"))
    assert not plain.rank_16 and larger == dataclasses.replace(plain, rank_16=True)
    assert plain.name == "adaptive-u12-int8-w8" and larger.name == "adaptive-u12-int8-w8-r16"
    assert plain.state_bytes(24, 32, 128, 128) == larger.state_bytes(24, 32, 128, 128)
    torch.save({"costs": {"output": decaying_costs(96)}}, tmp_path / "costs.pt")

    def sizes(config):
        columns = uneven.load_columns(tmp_path / "costs.pt", config.rank, 3, 32, config.period, config.rank_16)
        return set(columns.flatten().tolist())

    assert sizes(plain) == {4, 8, uneven.DENSE} and sizes(larger) == {4, 8, 16, uneven.DENSE}
    for name in ("adaptive-u12-bf16-r16", "adaptive-u12-bf16-w16-r16", "adaptive-r16-w8-r16"):
        with pytest.raises(ValueError, match="-r16 is for uneven ranks"):
            AdaptiveState.parse(name)


def test_dense_step_is_the_model_rule():
    from lowrank_qwen.hf_reference import torch_recurrent_gated_delta_rule

    generator = torch.Generator().manual_seed(0)
    tokens, heads = 9, 3
    q, k = torch.randn(2, tokens, heads, 16, generator=generator)
    v = torch.randn(tokens, heads, 12, generator=generator)
    log_decay, beta = -torch.rand(tokens, heads, generator=generator), torch.rand(tokens, heads, generator=generator)
    expected, final = torch_recurrent_gated_delta_rule(
        *(x[None] for x in (q, k, v)),
        log_decay[None],
        beta[None],
        initial_state=None,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
    )
    state = torch.zeros(heads, 12, 16)
    for t in range(tokens):
        # The model's rule scales the queries itself.
        output, state = adaptive.dense_step(state, q[t] / 4, k[t], v[t], log_decay[t].exp(), beta[t])
        assert torch.allclose(output, expected[0, t], atol=1e-5)
    assert torch.allclose(state, final[0].mT, atol=1e-5)


def test_ranks_for_the_heads_of_one_gpu(tmp_path):
    """16 GPUs hold 6 of the 96 heads of Kimi K3 each: rows of 96 columns, with room for one dense state."""
    layout = pytest.importorskip("lowrank_qwen.sglang_kda.store").layout
    config, layers, heads = AdaptiveState.parse("adaptive-u16-bf16-w8-r16"), 5, 96
    torch.save({"costs": {"output": decaying_costs(layers * heads)}}, tmp_path / "costs.pt")
    whole, _ = layout(config, str(tmp_path / "costs.pt"), False, layers, heads)
    assert whole.shape == (layers, heads) and whole.sum() <= 16 * layers * heads
    for gpus in (2, 8, 16):
        mine = heads // gpus
        for gpu in range(gpus):
            part = slice(1, 4), slice(gpu * mine, (gpu + 1) * mine)
            columns, _ = layout(config, str(tmp_path / "costs.pt"), False, layers, heads, part)
            assert columns.shape == (3, mine) and columns.sum() <= 16 * 3 * mine
            assert (columns == uneven.DENSE).sum() <= 3 * (16 * mine // uneven.DENSE)
            used = set()
            for (row, start), size in zip(
                uneven.places(columns, 16 * mine).view(-1, 2).tolist(), columns.flatten().tolist()
            ):
                cells = {(row, start + i) for i in range(size)}
                assert not cells & used and start + size <= 16 * mine and start % size == 0
                used |= cells


def test_ablation_ranks_change_the_choice_but_not_the_memory():
    from ablation_ranks import variants

    generator = torch.Generator().manual_seed(0)
    shape = torch.linspace(1, 0, 129)[None]
    costs = {k: torch.rand(50, 1, generator=generator) ** 8 * shape**4 for k in ("output", "energy")}
    chosen = {k: uneven.allocate(cost, 16, (4, 8, 16)) for k, cost in variants(costs).items()}
    assert (chosen["uniform"] == 16).all()
    assert chosen["energy"].sum() <= 16 * 50
    assert (chosen["energy"] == uneven.allocate(costs["energy"], 16, (4, 8, 16))).all()
    assert (chosen["energy"] != uneven.allocate(costs["output"], 16, (4, 8, 16))).any()
