import asyncio
import httpx


def format_recommendations(picks):
    if not picks:
        return "No High Confidence Trade Today"
    lines = ["AI Intraday Trading Assistant — paper-trading research only"]
    for number, pick in enumerate(picks[:5], 1):
        lines += [
            f"{number}. {pick.symbol} — {pick.action}",
            f"Entry ₹{pick.entry:.2f} | SL ₹{pick.stop_loss:.2f} | Target ₹{pick.target:.2f}",
            f"Probability {pick.probability:.0%} | Qty {pick.quantity or 'n/a'}",
            pick.reasons[0],
        ]
    return "\n".join(lines)


async def send(webhook_url, picks, retries: int = 3):
    if not webhook_url:
        return False
    payload = {"text": format_recommendations(picks)}
    async with httpx.AsyncClient(timeout=httpx.Timeout(10, connect=5)) as client:
        for attempt in range(retries):
            try:
                response = await client.post(webhook_url, json=payload)
                response.raise_for_status()
                return True
            except httpx.HTTPError:
                if attempt == retries - 1:
                    raise
                await asyncio.sleep(2**attempt)
    return False
