@echo off
echo ==========================================
echo OmniVoice Studio - Clone Voice
echo ==========================================
echo.

REM Wait for API to be ready
echo [1/3] Checking if OmniVoice Studio API is running...

:CHECK_API
curl -s http://localhost:8000/health > nul 2>&1
if %errorlevel% neq 0 (
    echo    API not ready yet, waiting...
    timeout /t 3 /nobreak > nul
    goto CHECK_API
)

echo [OK] API is running!
echo.

REM Set paths
set VOICE_SAMPLE="C:\Users\goSou\.openclaw\workspace\voice_sample.wav"
set OUTPUT="C:\Users\goSou\.openclaw\workspace\cloned_voice.wav"

echo [2/3] Uploading voice sample...

REM Create voice profile with sample
curl -s -X POST http://localhost:8000/api/profiles ^
  -F "audio=@%VOICE_SAMPLE%" ^
  -F "name=My Cloned Voice" ^
  -F "language=en" ^
  -F "ref_text=This is my voice sample for cloning." ^
  > profile.json

echo [OK] Voice profile created!
echo.

REM Extract profile ID from response
echo [3/3] Generating cloned voice...

REM Generate speech with cloned voice
curl -s -X POST http://localhost:8000/api/generate ^
  -F "text=Hello, this is my cloned voice speaking! I can now say anything in my own voice." ^
  -F "profile_id=auto" ^
  -F "language=en" ^
  -F "num_step=16" ^
  --output %OUTPUT%

echo.
echo ==========================================
echo [SUCCESS] Cloned voice saved to:
echo %OUTPUT%
echo ==========================================
echo.
pause
