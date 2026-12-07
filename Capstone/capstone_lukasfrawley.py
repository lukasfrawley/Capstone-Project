"""
ISM2411 Capstone - Arena Ticket Sales Analysis
Author: Lukas Frawley
Date: 12/06/2026

Business Questions:
  1. Which event type drives the most revenue, and what share of total is it?
  2. Do last-minute buyers (0-2 days before the event) pay more per ticket
     than other buyers, and which sales channel do they use?
  3. How do Group, Season Member, and Single Game fans differ in average
     order size (tickets per order)?

AI Disclosure: used claude to help me find the right way to clean the data, and to help me make the charts look cleaner. 
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# make sure the charts folder exists so savefig does not fail
os.makedirs("charts", exist_ok=True)

# -- 1. LOAD ------------------------------------------------------------
DATA_FILE = "data/capstone_ticket_sales.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# M13 - DATA QUALITY ISSUES I OBSERVED (before cleaning):
#  - Column names have spaces and capitals ("Ticket Price")
#  - purchase_date has 36 blanks, some dates typed another way, and junk like TBD
#  - ticket_price is text with "$" and commas, and some negatives (refunds)
#  - event_type has wrong capitals, extra spaces, and the misspelling "Concrt"
#  - sales_channel has blanks (text) and days_before_event has blanks (number)
#  - there are exact duplicate rows
#  - tickets has impossible values: 9999 and 0

# -- 2. CLEAN -----------------------------------------------------------
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Parse purchase_date - coerce bad dates to NaT
# Reason: format="mixed" lets pandas read dates typed another way (01/09/2025);
# real junk like "TBD" or 2025-02-30 becomes NaT instead of crashing
df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed", errors="coerce")

# Drop rows missing a usable purchase date
# Reason: cannot do monthly or seasonal analysis without an order date
df = df.dropna(subset=["purchase_date"])

# Fix ticket_price: strip "$" and ",", convert to float
# Reason: text cannot be multiplied or averaged
df["ticket_price"] = df["ticket_price"].str.replace("$", "", regex=False)
df["ticket_price"] = df["ticket_price"].str.replace(",", "", regex=False).astype(float)

# Exclude refunds (negative ticket_price)
# Reason: questions focus on sales; refunds would lower revenue and averages
print("Refunds removed:", (df["ticket_price"] < 0).sum())
df = df[df["ticket_price"] >= 0]

# Remove impossible values that describe() reveals
# Reason: 9999 tickets is a placeholder someone typed, and 0 tickets is not a real order
df = df[df["tickets"] != 9999]
df = df[df["tickets"] > 0]

# Fill missing days_before_event with median (low %, aggregate impact minimal)
df["days_before_event"] = df["days_before_event"].fillna(df["days_before_event"].median())

# Fill missing sales_channel with "Unknown"
# Reason: dropping those rows would throw away valid sales
df["sales_channel"] = df["sales_channel"].fillna("Unknown")

# Fix category typos: case and spaces first, then the misspelling
# that value_counts() shows
df["event_type"] = df["event_type"].str.strip().str.replace("  ", " ").str.title()
print(df["event_type"].value_counts())    # spot the misspelling
df["event_type"] = df["event_type"].replace({"Concrt": "Concert"})

# Remove duplicates
# Reason: an exact duplicate row is the same order counted twice
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# -- 3. DERIVED COLUMNS -------------------------------------------------
df["revenue"] = df["ticket_price"] * df["tickets"]
df["month"] = df["purchase_date"].dt.month
df["quarter"] = df["purchase_date"].dt.quarter

# -- 4. DESCRIPTIVE SUMMARY ---------------------------------------------
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by seat section:")
print(df.groupby("seat_section")["revenue"].sum().sort_values(ascending=False))

# -- 5. BUSINESS QUESTION 1 ---------------------------------------------
# Which event type drives the most revenue, and what share of total is it?
revenue_by_event = df.groupby("event_type")["revenue"].sum().sort_values(ascending=False)
print("\nRevenue by event type:")
print(revenue_by_event)
print("Share of total (%):")
print(revenue_by_event / revenue_by_event.sum() * 100)

plt.figure(figsize=(8, 5))
plt.bar(revenue_by_event.index, revenue_by_event.values)
plt.title("Total Revenue by Event Type")
plt.xlabel("Event type")
plt.ylabel("Revenue ($)")
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_event.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding:  Concerts drove $1,260,746 in revenue, 48.4% of the total, vs 15.5% for Hockey, the next highest event type.

# -- 6. BUSINESS QUESTION 2 ---------------------------------------------
# Do last-minute buyers (0-2 days before the event) pay more per ticket,
# and which sales channel do they use?
df["last_minute"] = df["days_before_event"] <= 2
avg_price = df.groupby("last_minute")["ticket_price"].mean()
avg_price.index = ["Other buyers (3+ days)", "Last minute (0-2 days)"]
print("\nAverage ticket price:")
print(avg_price)

last_minute_orders = df[df["last_minute"]]
print("Share of last-minute orders by channel (%):")
print(last_minute_orders["sales_channel"].value_counts() / len(last_minute_orders) * 100)

plt.figure(figsize=(7, 5))
plt.bar(avg_price.index, avg_price.values)
plt.title("Average Ticket Price: Last-Minute vs Other Buyers")
plt.xlabel("When the ticket was bought")
plt.ylabel("Average ticket price ($)")
plt.tight_layout()
plt.savefig("charts/q2_price_by_timing.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: # Finding: Last-minute buyers (0-2 days before the event) paid an average of $113.51 per ticket, vs $89.33 for other buyers, about 27% more, and 56.7% of last-minute orders came through the Mobile App.

# -- 7. BUSINESS QUESTION 3 ---------------------------------------------
# How do Group, Season Member, and Single Game fans differ in average order size?
avg_tickets = df.groupby("fan_type")["tickets"].mean().sort_values(ascending=False)
print("\nAverage tickets per order:")
print(avg_tickets)

plt.figure(figsize=(7, 5))
plt.bar(avg_tickets.index, avg_tickets.values)
plt.title("Average Tickets per Order by Fan Type")
plt.xlabel("Fan type")
plt.ylabel("Average tickets per order")
plt.tight_layout()
plt.savefig("charts/q3_order_size_by_fan.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Group orders averaged 24.7 tickets, vs 2.7 for Single Game and 2.6 for Season Member fans, so Group orders are about 9 times larger.

# -- 8. SAVE CLEAN DATA -------------------------------------------------
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")