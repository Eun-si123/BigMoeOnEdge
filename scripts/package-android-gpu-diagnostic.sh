#!/usr/bin/env bash
# Package an already cross-compiled ARM64 GPU build for side-by-side testing.
# Optional --update uses the original package ID and requires a signing key.
# No installation or publication. Android SDK and NDK are required.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$(realpath "${1:?usage: package-android-gpu-diagnostic.sh <native-bin> <output.apk>}")"
OUT="$(realpath -m "${2:?output APK path}")"
MODE="${3:-}"
EXTRA_GRADLE=()
if [[ "$MODE" == "--update" ]]; then
    test -s "$ROOT/examples/android/keystore.properties" || { echo "Update signing properties required" >&2; exit 1; }
    EXTRA_GRADLE+=(-PbmoeGpuUpdate)
elif [[ -n "$MODE" ]]; then
    echo "Unknown mode: $MODE" >&2; exit 1
fi
NDK="${ANDROID_NDK_HOME:?set ANDROID_NDK_HOME}"
SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:?set ANDROID_HOME or ANDROID_SDK_ROOT}}"
[ "$(uname -s)" = Linux ] || { echo 'This local packaging script requires Linux'; exit 1; }
TOOLS="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
STL="$NDK/toolchains/llvm/prebuilt/linux-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so"
# A fresh private directory: never delete or overwrite the normal app's jniLibs.
STAGE="$(mktemp -d "$ROOT/build-arm64-gpu-jni.XXXXXX")"
trap 'rm -rf -- "$STAGE"' EXIT
JNI="$STAGE/arm64-v8a"; mkdir "$JNI"
for n in libggml-base.so libggml.so libllama.so libllama-common.so libmtmd.so libggml-opencl.so libggml-vulkan.so; do cp "$BIN/$n" "$JNI/"; done
shopt -s nullglob
cp "$BIN"/libggml-cpu-android_armv8.0_1.so "$JNI/"
for n in "$BIN"/libggml-cpu-android_armv*.so; do cp "$n" "$JNI/"; done
cp "$BIN/bmoe-cli" "$JNI/libbmoe-cli.so"
cp "$BIN/bmoe-server" "$JNI/libbmoe-server.so"
cp "$BIN/bmoe_opencl_stream_upload_test" "$JNI/libbmoe-opencl-stream-test.so"
if [[ -f "$BIN/bmoe_snapdragon_probe" ]]; then
    cp "$BIN/bmoe_snapdragon_probe" "$JNI/libbmoe-snapdragon-probe.so"
fi
cp "$STL" "$JNI/"
for lib in "$JNI"/*.so; do
    "$TOOLS/llvm-readelf" -h "$lib" | grep -q 'Machine:.*AArch64'
    # Keep ELF dynamic symbols and entry points, remove only debug sections.
    "$TOOLS/llvm-strip" --strip-debug "$lib"
done
# In particular do not package the link-only OpenCL ICD loader (vendor library is used).
cd "$ROOT/examples/android"
ANDROID_HOME="$SDK" ANDROID_SDK_ROOT="$SDK" ./gradlew --offline -PbmoeGpuDiagnostic "-PbmoeGpuDiagnosticJniDir=$STAGE" "${EXTRA_GRADLE[@]}" :app:assembleDevDebug
APK="$PWD/app/build/outputs/apk/dev/debug/app-dev-debug.apk"
[ -s "$APK" ]
mkdir -p "$(dirname "$OUT")"
cp "$APK" "$OUT"
sha256sum "$OUT" > "$OUT.sha256"
echo "Diagnostic APK: $OUT"
