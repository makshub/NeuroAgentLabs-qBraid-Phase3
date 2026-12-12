#!/usr/bin/env python
"""
check_org_info.py -- READ-ONLY diagnostic (v2).

Uses the REAL, verified qbraid_core mechanism (confirmed by reading the
installed package source directly): session.get_user_auth_metadata(), which
calls GET /users/verify and returns your user metadata, including the
'organizationId' actually tied to your API key.

Note: for the standard QbraidProvider path, there is no "QBRAID_ORGANIZATION_ID"
env var in the real SDK -- which org you're in is determined by which API key
you authenticate with. This script only reads; it makes no changes.
"""
import json
import sys

try:
    from qbraid_core.sessions import QbraidSessionV1
except ImportError:
    print("qbraid_core is not installed in this environment. Try:")
    print("    pip install qbraid-core")
    sys.exit(1)

session = QbraidSessionV1()  # reads api-key/url from ~/.qbraid/qbraidrc automatically

try:
    metadata = session.get_user_auth_metadata()
except Exception as e:
    print(f"Request failed: {type(e).__name__}: {e}")
    sys.exit(1)

print("User auth metadata (from GET /users/verify):")
print("-" * 80)
print(json.dumps(metadata, indent=2))
print("-" * 80)
print(f"\nOrganization ID tied to THIS API key: {metadata.get('organizationId')}")

# Also show the credit balance for that same org, using the same real client
# path the working `qbraid account credits` CLI command uses.
try:
    from qbraid_core.client import QbraidClientV1
    client = QbraidClientV1(session=session)
    balance = client.get_credits_balance()
    print("\nCredit balance for this org (from GET /billing/credits/balance):")
    print(json.dumps(balance, indent=2))
except Exception as e:
    print(f"\n(could not fetch credit balance: {type(e).__name__}: {e})")
