import argparse
import asyncio
import json
import time
import statistics

import httpx


async def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--url", required=True)
    parser.add_argument("--payload", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--duration", type=int, default=60)

    args = parser.parse_args()

    with open(args.payload, encoding="utf-8") as f:
        payload = json.load(f)

    successful = 0
    failed = 0
    latencies = []
    status_codes = {}

    deadline = time.monotonic() + args.duration

    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency,
    )

    async with httpx.AsyncClient(
        timeout=20,
        limits=limits,
    ) as client:

        async def worker():

            nonlocal successful, failed

            while time.monotonic() < deadline:

                started = time.perf_counter()

                try:
                    response = await client.post(
                        args.url,
                        json=payload,
                    )

                    elapsed = time.perf_counter() - started
                    latencies.append(elapsed)

                    status_codes[response.status_code] = (
                        status_codes.get(response.status_code, 0) + 1
                    )

                    if response.status_code == 200:
                        successful += 1
                    else:
                        failed += 1

                except Exception as exc:
                    failed += 1

        await asyncio.gather(
            *[
                worker()
                for _ in range(args.concurrency)
            ]
        )

    print("\n=== Load Test Results ===")
    print("Duration:", args.duration, "seconds")
    print("Concurrency:", args.concurrency)
    print("Successful requests:", successful)
    print("Failed requests:", failed)
    print("Status codes:", status_codes)

    if latencies:
        print(
            "Average latency:",
            round(statistics.mean(latencies) * 1000, 2),
            "ms"
        )

        print(
            "P95 latency:",
            round(
                sorted(latencies)[int(len(latencies) * 0.95) - 1]
                * 1000,
                2
            ),
            "ms"
        )

    print(
        "Total requests:",
        successful + failed
    )


if __name__ == "__main__":
    asyncio.run(main())
