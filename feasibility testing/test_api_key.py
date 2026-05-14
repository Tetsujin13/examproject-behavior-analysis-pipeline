"""
Simple test script to verify your Anthropic API key works
"""
from dotenv import load_dotenv
import os

load_dotenv()

print("="*50)
print("ANTHROPIC API KEY TEST")
print("="*50)

api_key = os.getenv("ANTHROPIC_API_KEY")

if not api_key:
    print("ERROR: No API key found in .env file")
    exit(1)

print(f"API Key loaded: {api_key[:25]}...{api_key[-10:]}")
print(f"Key length: {len(api_key)} characters")
print()

try:
    from anthropic import Anthropic
    client = Anthropic(api_key=api_key)

    print("Attempting API call...")
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=50,
        messages=[{"role": "user", "content": "Say 'API key works!'"}]
    )

    print("SUCCESS! Your API key is working!")
    print("Response:", response.content[0].text)
    print()
    print("You can now run: python run_pipeline.py")

except Exception as e:
    print("FAILED! Error:", str(e))
    print()
    print("Please check:")
    print("1. console.anthropic.com/settings/keys - Is key active?")
    print("2. console.anthropic.com/settings/billing - Do you have credits?")
    print("3. Did you just create the key? Wait 2-3 minutes and try again")
    print("4. Try creating a completely NEW API key")
