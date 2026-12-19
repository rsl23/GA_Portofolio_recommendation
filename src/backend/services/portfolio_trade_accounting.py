"""Reporting details for the recorded execution and weighted-average basis."""

from decimal import Decimal, InvalidOperation


def sum_known(values):
    values = list(values)
    return sum(values) if all(value is not None for value in values) else None


def execution_details(delta, prices, basis, recorded_fee, metadata):
    """Use the stored rates only when they reconcile with the recorded fee."""
    rates = {}
    for action in ("BUY", "SELL"):
        raw = metadata.get(f"{action.lower()}_fee_rate", 0 if recorded_fee == 0 else None)
        try:
            rate = Decimal(str(raw))
        except (InvalidOperation, TypeError, ValueError):
            rate = None
        rates[action] = rate if rate is not None and rate.is_finite() and 0 <= rate <= 1 else None

    trades = []
    for ticker, change in sorted(delta.items()):
        action = "BUY" if change > 0 else "SELL"
        price = prices.get(ticker)
        shares = abs(change) * 100
        gross = shares * price if price is not None else None
        rate = rates[action]
        fee = gross * rate if gross is not None and rate is not None else None
        average_cost = basis.get(ticker) if action == "SELL" else None
        sold_cost = shares * average_cost if average_cost is not None else None
        realized = gross - sold_cost if gross is not None and sold_cost is not None else None
        trades.append({
            "ticker": ticker, "action": action, "lots": float(abs(change)),
            "execution_price": price, "average_cost": average_cost,
            "gross_value": gross, "cost_basis_value": sold_cost,
            "fee_rate": rate, "fee": fee, "realized_pnl": realized,
        })

    computed_fee = sum_known(trade["fee"] for trade in trades)
    fees_match = (recorded_fee is not None and computed_fee is not None
                  and abs(computed_fee - recorded_fee) <= Decimal("0.05"))
    for trade in trades:
        if not fees_match:
            trade["fee_rate"] = trade["fee"] = None
        gross, fee = trade["gross_value"], trade["fee"]
        if gross is not None and fee is not None:
            trade["cash_flow"] = gross - fee if trade["action"] == "SELL" else -gross - fee
        else:
            trade["cash_flow"] = None
        realized = trade["realized_pnl"]
        trade["realized_pnl_after_sell_fee"] = realized - fee if realized is not None and fee is not None else None

    sales = [trade for trade in trades if trade["action"] == "SELL"]
    profit = sum_known(max(trade["realized_pnl"], 0) if trade["realized_pnl"] is not None else None
                       for trade in sales)
    loss = sum_known(min(trade["realized_pnl"], 0) if trade["realized_pnl"] is not None else None
                     for trade in sales)
    summary = {
        "realized_profit": profit, "realized_loss": loss,
        "buy_fees": sum_known(trade["fee"] for trade in trades if trade["action"] == "BUY"),
        "sell_fees": sum_known(trade["fee"] for trade in sales),
        "recorded_transaction_costs": recorded_fee,
    }

    def serialize_amounts(row):
        return {key: float(value) if isinstance(value, Decimal) else value for key, value in row.items()}

    return {**serialize_amounts(summary), "trades": [serialize_amounts(trade) for trade in trades]}
