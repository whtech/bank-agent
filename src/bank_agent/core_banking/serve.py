"""Run the mock legacy core system as its own HTTP service (port 8100)."""

import uvicorn

from bank_agent.config import get_settings
from bank_agent.core_banking.legacy_app import CoreState, create_app

if __name__ == "__main__":
    s = get_settings()
    uvicorn.run(create_app(CoreState.from_seed(s.seed_file, s.today()), s.core_api_key), port=8100)
