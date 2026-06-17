@echo off
echo ==========================================
echo OmniVoice Studio Voice Clone
echo ==========================================
echo.

REM Check if API is running
curl -s http://localhost:8000/health > nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] OmniVoice Studio API is not running!
    echo.
    echo Please:
    echo 1. Open OmniVoice Studio desktop app
    echo 2. Wait for it to fully load (first launch takes 5-10 minutes)
    echo 3. Run this script again
    echo.
    pause
    exit /b 1
)

echo [OK] OmniVoice Studio API is running

REM Set paths
set VOICE_SAMPLE="C:\Users\goSou\.openclaw\workspace\voice_sample.wav"
set OUTPUT_DIR="C:\Users\goSou\.openclaw\workspace\cloned_voice_output.wav"

echo.
echo [INFO] Uploading voice sample...

REM Upload voice as profile
curl -s -X POST http://localhost:8000/api/profiles ^
  -F "audio=@%VOICE_SAMPLE%" ^
  -F "name=My Cloned Voice" ^
  -F "language=en" ^
  -F "ref_text=This is my voice sample for cloning." ^
  > profile_response.json

if %errorlevel% neq 0 (
    echo [ERROR] Failed to upload voice profile
    pause
    exit /b 1
)

echo [OK] Voice profile created

REM Extract profile ID (simplified - just show the response)
type profile_response.json

echo.
echo [INFO] Generating cloned voice...
echo "Hello, this is my cloned voice speaking!"

REM Generate speech with cloned voice
curl -s -X POST http://localhost:8000/api/generate ^
  -F "text=Hello, this is my cloned voice speaking! This is a test of voice cloning with OmniVoice Studio." ^
  -F "profile_id=auto" ^
  -F "language=en" ^
  -F "num_step=16" ^
  --output %OUTPUT_DIR%

if %errorlevel% neq 0 (
    echo [ERROR] Failed to generate speech
    pause
    exit /b 1
)

echo.
echo ==========================================
echo [SUCCESS] Cloned voice saved to:
echo %OUTPUT_DIR%
echo ==========================================
echo.
pause
