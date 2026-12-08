import asyncio
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.main import app

async def test_startup():
    print("Testing backend lifespan startup...")
    t0 = time.time()
    async with app.router.lifespan_context(app):
        print(f"Lifespan startup succeeded in {time.time() - t0:.2f}s!")
        print("Prediction service:", getattr(app.state, "prediction_service", None))
        print("Advisory service:", getattr(app.state, "advisory_service", None))

if __name__ == "__main__":
    asyncio.run(test_startup())
