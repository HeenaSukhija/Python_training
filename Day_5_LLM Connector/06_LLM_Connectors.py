"""
Day 5 - LLM Connector: provider-independent wrapper that returns validated JSON.

Setup (PowerShell):
    pip install -U instructor openai pydantic
    $env:OPENAI_API_KEY="sk-your-key"
    python llm_connector.py

Optional - to also use Claude:
    pip install -U anthropic
    $env:ANTHROPIC_API_KEY="sk-ant-your-key"
"""

import json
from typing import Type, TypeVar

import instructor
from pydantic import BaseModel, Field, field_validator

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# 1. MODEL ABSTRACTION - one interface, many providers
# ---------------------------------------------------------------------------
class LLMConnector:
    """Call any supported LLM and get back a validated Pydantic object."""

    def __init__(self, provider: str = "openai", model: str | None = None,
                 max_retries: int = 3):
        self.provider = provider.lower()
        self.max_retries = max_retries

        if self.provider == "openai":
            from openai import OpenAI
            self.client = instructor.from_openai(OpenAI())
            self.model = model or "gpt-4o-mini"
        elif self.provider == "anthropic":
            from anthropic import Anthropic
            self.client = instructor.from_anthropic(Anthropic())
            self.model = model or "claude-haiku-4-5"
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    def generate(self, prompt: str, response_model: Type[T],
                 system: str = "You are a precise data extraction assistant.") -> T:
        """Send a prompt, return a validated object. Retries on invalid output."""
        kwargs = dict(
            model=self.model,
            response_model=response_model,
            max_retries=self.max_retries,          # 5. RETRIES
            messages=[
                {"role": "system", "content": system},   # 2. PROMPTS
                {"role": "user", "content": prompt},
            ],
        )
        if self.provider == "anthropic":
            kwargs["max_tokens"] = 1024             # required by Anthropic

        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception as e:
            raise RuntimeError(
                f"[{self.provider}/{self.model}] failed after "
                f"{self.max_retries} retries: {e}"
            ) from e


# ---------------------------------------------------------------------------
# 3. STRUCTURED OUTPUT + 4. VALIDATION - schemas with rules
# ---------------------------------------------------------------------------
class User(BaseModel):
    name: str = Field(description="Full name of the person")
    age: int = Field(description="Age in years")
    email: str = Field(description="Email address")

    @field_validator("age")
    @classmethod
    def age_must_be_realistic(cls, v):
        if not 0 < v < 120:
            raise ValueError("age must be between 1 and 119")
        return v

    @field_validator("email")
    @classmethod
    def email_must_have_at(cls, v):
        if "@" not in v:
            raise ValueError("email must contain @")
        return v


class UserList(BaseModel):
    users: list[User]


class Invoice(BaseModel):
    vendor: str
    invoice_number: str
    total_amount: float = Field(gt=0, description="Total in INR, must be > 0")
    items: list[str]


# ---------------------------------------------------------------------------
# Demo - produces the "sample outputs" deliverable
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    llm = LLMConnector(provider="openai")   # change to "anthropic" to switch
    results = {}

    print("=== 1. Extract one user from text ===")
    user = llm.generate(
        "Priya Sharma is 28 years old, reach her at priya.s@example.com",
        User,
    )
    print(user)
    results["single_user"] = user.model_dump()

    print("\n=== 2. Generate multiple users ===")
    team = llm.generate("Create 3 realistic sample users", UserList)
    for u in team.users:
        print(u)
    results["multiple_users"] = team.model_dump()

    print("\n=== 3. Extract invoice data ===")
    invoice = llm.generate(
        "Invoice INV-2041 from Sharma Traders: 2 laptops, 1 printer. "
        "Grand total Rs. 1,45,500.",
        Invoice,
    )
    print(invoice)
    results["invoice"] = invoice.model_dump()

    print("\n=== 4. Validation in action (no LLM call) ===")
    try:
        User(name="Test", age=250, email="not-an-email")
    except Exception as e:
        print("Rejected as expected:\n", e)

    with open("sample_outputs.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nSaved sample outputs to sample_outputs.json")