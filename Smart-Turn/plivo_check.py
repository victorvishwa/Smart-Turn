import os
import sys
import json
from typing import Optional

import requests
from dotenv import load_dotenv


PLIVO_API_BASE = "https://api.plivo.com/v1/Account"


def getenv_str(name: str) -> str:
    v = os.getenv(name)
    return v.strip() if isinstance(v, str) else ""


def check_credentials() -> dict:
    auth_id = getenv_str("PLIVO_AUTH_ID")
    auth_token = getenv_str("PLIVO_AUTH_TOKEN")
    from_number = getenv_str("PLIVO_FROM_NUMBER")

    missing = [k for k, v in {
        "PLIVO_AUTH_ID": auth_id,
        "PLIVO_AUTH_TOKEN": auth_token,
    }.items() if not v]
    if missing:
        return {"ok": False, "error": f"Missing env: {', '.join(missing)}"}

    # 1) Verify account auth
    acc_url = f"{PLIVO_API_BASE}/{auth_id}/"
    acc_resp = requests.get(acc_url, auth=(auth_id, auth_token), timeout=20)
    if acc_resp.status_code == 401:
        return {"ok": False, "error": "Authentication failed (401)."}
    if acc_resp.status_code >= 400:
        return {"ok": False, "error": f"Account check failed: HTTP {acc_resp.status_code} - {acc_resp.text}"}

    try:
        account = acc_resp.json()
    except Exception:
        account = {"raw": acc_resp.text}

    result = {
        "ok": True,
        "account": {
            "auth_id": account.get("auth_id") or auth_id,
            "cash_credits": account.get("cash_credits"),
            "resource_uri": account.get("resource_uri"),
        }
    }

    # 2) Optionally verify from_number ownership/capabilities
    if from_number:
        num_url = f"{PLIVO_API_BASE}/{auth_id}/Number/{from_number}/"
        num_resp = requests.get(num_url, auth=(auth_id, auth_token), timeout=20)
        if num_resp.status_code == 404:
            result["from_number"] = {"exists": False, "error": "FROM number not found in account."}
        elif num_resp.status_code >= 400:
            result["from_number"] = {"exists": False, "error": f"Lookup error HTTP {num_resp.status_code}: {num_resp.text}"}
        else:
            try:
                nd = num_resp.json()
            except Exception:
                nd = {"raw": num_resp.text}
            result["from_number"] = {
                "exists": True,
                "number": nd.get("number", from_number),
                "region": nd.get("region"),
                "voice_enabled": bool(nd.get("voice_enabled") or nd.get("voice", {}).get("enabled")),
                "sms_enabled": bool(nd.get("sms_enabled") or nd.get("sms", {}).get("enabled")),
                "status": nd.get("status") or nd.get("number_status"),
            }

    return result


def main(argv: Optional[list] = None) -> int:
    load_dotenv()
    res = check_credentials()
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())


