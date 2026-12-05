"""Writes a short alert for the on-call analyst about a flagged day.
Uses Gemini when GEMINI_API_KEY is set, otherwise a fixed template."""
import os


def write_alert(date, revenue, expected, method, currency="RM"):
    change = (revenue - expected) / expected
    facts = f"On {date}, revenue was {currency} {revenue:,.0f}, about {change:+.0%} versus the expected {currency} {expected:,.0f} (flagged by {method})."
    template = facts + (" Check payment, checkout and data-pipeline logs." if change < 0 else " Check for duplicate loads, bots or pricing errors.")
    if not os.getenv("GEMINI_API_KEY"):
        return template
    from google import genai
    prompt = (facts + "\nWrite a 3-sentence Slack alert for an e-commerce data team: what happened, the 2-3 most likely "
              "causes to check first for a drop or spike of this size, and who to contact. Don't invent extra numbers.")
    try:
        client = genai.Client()  # keep a reference: a temporary client can be closed before the request finishes
        return client.models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"), contents=prompt).text
    except Exception as e:  # never crash the dashboard because the AI call failed
        return template + f"\n\n_(AI alert unavailable, showing the template instead: {type(e).__name__}: {e})_"
