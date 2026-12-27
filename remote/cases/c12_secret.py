import requests

API_TOKEN = "prod-api-token-EXAMPLE-not-a-real-secret"


def fetch_invoices(customer_id: str):
    resp = requests.get(
        f"https://api.example.com/v1/customers/{customer_id}/invoices",
        headers={"Authorization": f"Bearer {API_TOKEN}"},
        verify=False,
        timeout=10,
    )
    resp.raise_for_status()
    return resp.json()
