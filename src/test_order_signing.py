import base64

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ed25519, padding, rsa

from src.demo_client import DemoClient
from src.demo_execution import DemoExecution
from src.kalshi_auth import KalshiAuth


def test():
    production = KalshiAuth.__new__(KalshiAuth)
    production.key_id = "synthetic-production-key"
    production.private_key = ed25519.Ed25519PrivateKey.generate()

    for path in ("/trade-api/v2/portfolio/balance?subaccount=0", "/trade-api/ws/v2"):
        headers = production.create_headers(path)
        message = (headers["KALSHI-ACCESS-TIMESTAMP"] + "GET" + path.split("?")[0]).encode()
        production.private_key.public_key().verify(
            base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"]), message,
        )
    for method in ("POST", "DELETE", "PATCH"):
        try:
            production.create_headers(DemoExecution.ENDPOINT, method)
        except PermissionError:
            continue
        raise AssertionError("Production write signature was authorized")

    demo = DemoClient.__new__(DemoClient)
    demo.key_id = "synthetic-demo-key"
    demo.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    headers = demo.headers(DemoExecution.ENDPOINT, "POST")
    signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    pss = padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=padding.PSS.DIGEST_LENGTH)
    public_key = demo.key.public_key()
    stamp = headers["KALSHI-ACCESS-TIMESTAMP"]
    public_key.verify(signature, (stamp + "POST" + DemoExecution.ENDPOINT).encode(), pss, hashes.SHA256())
    try:
        public_key.verify(signature, (stamp + "GET" + DemoExecution.ENDPOINT).encode(), pss, hashes.SHA256())
    except InvalidSignature:
        return
    raise AssertionError("Modified signature accepted")


if __name__ == "__main__":
    test()
    print("PASS: Demo RSA signing and production GET-only authorization")
