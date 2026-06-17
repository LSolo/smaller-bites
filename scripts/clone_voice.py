"""Clone voice using OmniVoice Studio API."""

import requests
import sys
import os

# OmniVoice Studio API endpoint
API_URL = "http://localhost:8000"

def check_api():
    """Check if OmniVoice API is running."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=5)
        return resp.status_code == 200
    except:
        return False

def clone_voice(voice_sample_path: str, text: str = "Hello, this is my cloned voice speaking!", language: str = "en"):
    """Clone voice and generate speech.
    
    Args:
        voice_sample_path: Path to voice sample audio file
        text: Text to speak in cloned voice
        language: Language code (default: en)
    
    Returns:
        Path to generated audio file
    """
    if not os.path.exists(voice_sample_path):
        raise FileNotFoundError(f"Voice sample not found: {voice_sample_path}")
    
    # Step 1: Upload voice sample as profile
    print(f"📤 Uploading voice sample: {voice_sample_path}")
    
    with open(voice_sample_path, "rb") as f:
        files = {"audio": f}
        data = {
            "name": "My Voice",
            "language": language,
            "ref_text": "This is my voice sample for cloning."
        }
        
        resp = requests.post(f"{API_URL}/api/profiles", files=files, data=data, timeout=30)
        
        if resp.status_code != 200:
            print(f"❌ Profile creation failed: {resp.status_code}")
            print(resp.text)
            return None
        
        profile = resp.json()
        profile_id = profile.get("id")
        print(f"✅ Voice profile created: {profile_id}")
    
    # Step 2: Generate speech with cloned voice
    print(f"🎙️ Generating speech: {text}")
    
    data = {
        "text": text,
        "profile_id": profile_id,
        "language": language,
        "num_step": 16,  # Quality steps
        "guidance_scale": 2.0,
        "speed": 1.0,
    }
    
    resp = requests.post(f"{API_URL}/api/generate", data=data, timeout=120)
    
    if resp.status_code != 200:
        print(f"❌ Generation failed: {resp.status_code}")
        print(resp.text)
        return None
    
    # Save generated audio
    output_path = "cloned_voice_output.wav"
    with open(output_path, "wb") as f:
        f.write(resp.content)
    
    print(f"✅ Cloned voice saved: {output_path}")
    return output_path

def main():
    # Check if API is running
    if not check_api():
        print("⚠️ OmniVoice Studio API not running!")
        print("Please start OmniVoice Studio desktop app first.")
        print("Or run: uv run python backend/main.py")
        sys.exit(1)
    
    # Get voice sample path
    voice_sample = sys.argv[1] if len(sys.argv) > 1 else "C:\\Users\\goSou\\.openclaw\\workspace\\voice_sample.wav"
    
    if not os.path.exists(voice_sample):
        print(f"❌ Voice sample not found: {voice_sample}")
        print("Usage: python clone_voice.py <path_to_voice_sample>")
        sys.exit(1)
    
    # Clone voice
    try:
        output = clone_voice(voice_sample)
        if output:
            print(f"\n🎉 Success! Cloned voice saved to: {output}")
            print("You can now use this voice for generation via the API.")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
