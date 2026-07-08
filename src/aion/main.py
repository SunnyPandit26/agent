"""Command-line entry point for AION."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path

from .app import AionApp


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser used by the entry point."""

    parser = argparse.ArgumentParser(prog="aion", description="AION runtime bootstrap")
    parser.add_argument("--config", type=Path, help="Path to the JSON settings file")
    return parser


def check_camera_connected() -> bool:
    """Check if a physical camera is connected on Windows."""
    if sys.platform != "win32":
        return False
    try:
        cmd = "Get-PnpDevice -Class Camera -Status OK -ErrorAction SilentlyContinue"
        res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, check=False)
        return "OK" in res.stdout
    except Exception:
        return False


def check_microphone_connected() -> bool:
    """Check if a physical microphone is connected on Windows."""
    if sys.platform != "win32":
        return False
    try:
        cmd = "Get-PnpDevice -Class AudioEndpoint -Status OK -ErrorAction SilentlyContinue"
        res = subprocess.run(["powershell", "-Command", cmd], capture_output=True, text=True, check=False)
        return "OK" in res.stdout and any(kw in res.stdout for kw in ("Microphone", "Mic", "AudioEndpoint"))
    except Exception:
        return False


def print_developer_console(app: AionApp) -> None:
    """Print the AION developer status console to stdout."""
    # Check dependencies
    config_ok = app.settings is not None
    logger_ok = True  # Setup logging did not raise
    memory_ok = app.memory_store is not None
    planner_ok = app.planner is not None

    brain_ok = "brain" in app.modules.names()
    voice_ok = "voice" in app.modules.names()
    vision_ok = "vision" in app.modules.names()
    gesture_ok = "gesture" in app.modules.names()

    cam_status = "Connected" if check_camera_connected() else "Disconnected"
    mic_status = "Connected" if check_microphone_connected() else "Disconnected"

    num_modules = len(app.modules.names())

    status_lines = [
        "=====================================",
        "            AION Runtime             ",
        "=====================================",
        f"Config ............... {'OK' if config_ok else 'FAILED'}",
        f"Logger ............... {'OK' if logger_ok else 'FAILED'}",
        f"Memory ............... {'OK' if memory_ok else 'FAILED'}",
        f"Planner .............. {'OK' if planner_ok else 'FAILED'}",
        f"Brain ................ {'OK' if brain_ok else 'FAILED'}",
        f"Voice ................ {'OK' if voice_ok else 'FAILED'}",
        f"Vision ............... {'OK' if vision_ok else 'FAILED'}",
        f"Gesture .............. {'OK' if gesture_ok else 'FAILED'}",
        f"Camera ............... {cam_status}",
        f"Microphone ........... {mic_status}",
        f"Loaded Modules ....... {num_modules}",
        "Runtime Status ....... Running",
        "=====================================",
    ]
    print("\n".join(status_lines))


async def run_app(config_path: Path | None) -> None:
    """Bootstrap the app, start core tasks, print console, and run main loop."""
    app = AionApp.bootstrap(config_path)

    # Start event bus background worker task
    await app.event_bus.start()

    # Start registered modules
    app.start()

    # Output developer console
    print_developer_console(app)

    # Main interactive REPL loop
    try:
        import os
        from .brain.module import BrainModule
        from .brain.models import BrainRequest, BrainSource

        brain_mod = app.container.resolve(BrainModule)
        brain_service = brain_mod.service

        print("\nEnter a request (e.g. 'write code to generate numbers', 'open browser', or type '/voice' to speak). Type 'exit' to quit.")
        loop = asyncio.get_running_loop()

        while True:
            # Run input() in an executor so it doesn't block the async event loop
            user_input = await loop.run_in_executor(None, input, "AION> ")
            user_input = user_input.strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break

            if user_input.lower() in ("/voice", "/mic"):
                # Record from microphone
                print("\n[Mic] Listening... Please speak now (start with 'Hey AION'). Recording for 4 seconds...")
                from .voice.providers import record_microphone
                from .voice.models import AudioSample, VoiceTurnRequest
                from .voice.module import VoiceModule

                temp_file = "user_mic_input.wav"
                success = await loop.run_in_executor(None, record_microphone, temp_file, 4.0)

                if not success or not os.path.exists(temp_file):
                    print("[Mic] Error: Failed to capture audio from microphone.")
                    continue

                print("[Mic] Processing and transcribing...")
                try:
                    with open(temp_file, "rb") as f:
                        audio_bytes = f.read()

                    # Clean up file immediately
                    try:
                        os.unlink(temp_file)
                    except Exception:
                        pass

                    voice_mod = app.container.resolve(VoiceModule)
                    voice_request = VoiceTurnRequest(
                        samples=(AudioSample(audio=audio_bytes),)
                    )

                    result = await voice_mod.controller.handle_turn(voice_request)
                    if result.ignored:
                        print("[Mic] Command ignored (make sure to start with a wake word like 'Hey AION').")
                    else:
                        print(f"\n[Mic] Transcribed: {result.transcript.text}")
                        print("[AION Response]")
                        print(f"Goal:           {result.plan.goal if result.plan else 'None'}")
                        if result.speech:
                            print(f"Speaking:       {result.speech.text}")
                        print("=" * 40 + "\n")
                except Exception as e:
                    print(f"[Mic] Voice pipeline error: {e}")
                continue

            # Process the input using the Brain service
            request = BrainRequest(
                text=user_input,
                source=BrainSource.SYSTEM,
                conversation_id="interactive_console_session",
            )
            print(f"\nProcessing: {user_input}...")
            response = await brain_service.process_request(request)

            # Print the decision and response
            print("\n[AION Response]")
            print(f"Selected Agent: {response.decision.selected_agent.agent}")
            print(f"Response Text:  {response.decision.response_text}")
            if response.context.intent.required_capabilities:
                print(f"Required Caps:  {', '.join(response.context.intent.required_capabilities)}")
            print("=" * 40 + "\n")

    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Error in interactive REPL: {e}")
    finally:
        # Graceful shutdown
        app.stop()
        await app.event_bus.shutdown()


def main() -> int:
    """Run the AION bootstrap sequence."""

    parser = build_parser()
    args = parser.parse_args()
    try:
        asyncio.run(run_app(args.config))
    except KeyboardInterrupt:
        print("\nAION shutdown gracefully via KeyboardInterrupt.")
    except Exception as e:
        print(f"Error starting AION: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
