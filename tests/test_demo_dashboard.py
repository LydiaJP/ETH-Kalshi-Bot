from datetime import datetime, timezone

from streamlit.testing.v1 import AppTest

from dashboard import demo_panel
from src.reliable_io import atomic_json
from src.trading_control import TradingControl


def test_dashboard_persists_mode_and_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_panel, "DATA", tmp_path)
    monkeypatch.setenv("BOT_CONTROL_PASSWORD", "synthetic-test-password")
    monkeypatch.setenv("KALSHI_DEMO_AUTOMATION", "1")
    atomic_json(tmp_path / "worker_status.json", {
        "status": "PAUSED", "timestamp": datetime.now(timezone.utc).isoformat(),
        "account_verified_at": datetime.now(timezone.utc).isoformat(),
        "capital": {"verified": True, "opening_capital": "100"},
    })
    control = TradingControl(tmp_path / "demo_control.db")
    app = AppTest.from_string("from dashboard.demo_panel import render_demo_panel\nrender_demo_panel()").run()
    assert not app.exception
    assert app.button(key="demo_start").disabled
    app.text_input(key="demo_control_password").set_value("synthetic-test-password").run()
    app.radio(key="operating_mode").set_value("Demo").run()
    next(button for button in app.button if button.label == "Apply mode").click().run()
    assert control.status()["selected_mode"] == "demo"
    app.button(key="demo_start").click().run()
    assert control.status()["last_action"] == "DEMO_START"
    app.button(key="demo_pause").click().run()
    assert not control.status()["enabled"]
    app.button(key="demo_start").click().run()
    assert control.status()["enabled"]
    app.button(key="demo_emergency").click().run()
    assert control.status()["emergency_stop"]
    assert app.button(key="demo_start").disabled
    app.text_input(key="demo_reset_confirmation").set_value("RESET EMERGENCY").run()
    next(button for button in app.button if button.label == "Reset Emergency Stop").click().run()
    assert not control.status()["emergency_stop"]
    assert not control.status()["enabled"]
    assert not app.exception


def test_paper_balance_form_updates_only_simulated_cash(tmp_path, monkeypatch):
    from src.paper_trader import ACCOUNT, PaperTrader

    monkeypatch.setattr(demo_panel, "ROOT", tmp_path)
    monkeypatch.setattr(demo_panel, "DATA", tmp_path / "demo")
    monkeypatch.setenv("BOT_CONTROL_PASSWORD", "synthetic-test-password")
    (tmp_path / "config.yaml").write_text("paper_trading: {}\n")
    control = TradingControl(tmp_path / "demo/demo_control.db")
    trader = PaperTrader(control, {}, tmp_path / "data/live/paper")
    app = AppTest.from_string("from dashboard.demo_panel import render_demo_panel\nrender_demo_panel()").run()
    submit = lambda: next(button for button in app.button if button.label == "Update simulated balance")
    assert submit().disabled
    app.text_input(key="demo_control_password").set_value("synthetic-test-password").run()
    next(field for field in app.number_input if field.label == "New available Paper cash ($)").set_value(100.00)
    submit().click().run()
    assert not app.exception
    assert float(trader.ledger.get_account(ACCOUNT)["available_cash"]) == 100.0
    assert control.status()["enabled"] is False
