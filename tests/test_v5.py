import numpy as np
import pandas as pd

from backtest.v5 import FEATURES, describe, evaluate, features, predict, select


def test_threshold_does_not_look_ahead():
    day = pd.DataFrame(dict(minutes=[25, 20, 20, 30], probability=[.51,.1,.4,.9],
                            move=[.01,.02,.01,.08]))
    assert select(day, "threshold").name == 0
    assert select(day, "first").name == 2
    assert select(day, "leader").name == 1
    assert select(day.assign(probability=.49), "threshold") is None


def test_late_labels_do_not_influence_scores():
    train = pd.DataFrame({name: np.arange(12) for name in FEATURES})
    train["date"] = np.arange(12)
    train["hit"] = train.date % 2 == 0
    a = predict(train, 8)
    train.loc[8:, "hit"] = True
    np.testing.assert_allclose(a.probability, predict(train, 8).probability)


def test_opportunities_deduplicate_winning_days():
    df = pd.DataFrame(dict(market=["US"]*3, date=[1,1,2], hit=[True,True,False],
                           net=[.0075,.0075,-.007]))
    row = describe(df, ["market"]).iloc[0]
    assert (row.hits, row.days_with_hit, row.days) == (2, 1, 2)


def test_cash_and_separate_balances():
    df = pd.DataFrame(dict(market=["India","US"], date=[1,1], minutes=[20,20],
        probability=[.6,.2], move=[.01,.02], entry=[1,1], symbol=["A","B"],
        reason=["target","stop"], net=[.0075,-.007], buy=[100,100], sell=[101,99.5]))
    _, stats = evaluate(df)
    row = stats.query("market=='Combined' and mode=='threshold'").iloc[0]
    assert row.trades == 1
    np.testing.assert_allclose(row.total_pct, .375)


def test_group_features_use_only_same_basket():
    data = np.full((4,3,5),100.)
    data[-1,:,3] = [101.,103.,98.]
    f = features(data, np.array(["a","a","b"]))
    np.testing.assert_allclose(f.peer_move,[.02,.02,-.02])


def test_all_symbols_have_a_group():
    from backtest.v5 import GROUP, SYMBOLS
    for names in SYMBOLS.values():
        assert all(t.split(".")[0] in GROUP for t in names)


def test_earlier_predictions_exclude_current_and_future_dates():
    from backtest.v5 import walk_forward
    df = pd.DataFrame({name: np.arange(30) for name in FEATURES})
    df = df.assign(date=np.arange(30), market="India", hit=np.arange(30)%2==0)
    pred = walk_forward(df, 28)
    assert list(pred.date) == list(range(20,28))
    np.testing.assert_allclose(pred.base_rate, [.5]*5+[13/25]*3)
