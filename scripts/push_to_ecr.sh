#!/usr/bin/env bash
set -euo pipefail

# Publish the API image to the project's Amazon ECR repository.
# AWS credentials must be configured through the AWS CLI credential chain.
# Optionally set AWS_PROFILE, AWS_REGION, EXPECTED_ACCOUNT_ID,
# ECR_CREDENTIAL_HELPER_DIR, ECR_REPOSITORY, LOCAL_IMAGE, or IMAGE_TAG.

AWS_REGION="${AWS_REGION:-eu-north-1}"
EXPECTED_ACCOUNT_ID="${EXPECTED_ACCOUNT_ID:-403322446914}"
REPOSITORY_NAME="${ECR_REPOSITORY:-rain-tomorrow-australia}"
LOCAL_IMAGE="${LOCAL_IMAGE:-rain-tomorrow-australia:api}"
REMOTE_TAG="${IMAGE_TAG:-api-v1}"

export AWS_REGION
export AWS_DEFAULT_REGION="$AWS_REGION"
export AWS_SDK_LOAD_CONFIG="${AWS_SDK_LOAD_CONFIG:-true}"
export AWS_PAGER=""

# Add a custom credential-helper directory only when explicitly configured.
if [[ -n "${ECR_CREDENTIAL_HELPER_DIR:-}" ]]; then
    if [[ ! -d "$ECR_CREDENTIAL_HELPER_DIR" ]]; then
        echo "ERROR: ECR_CREDENTIAL_HELPER_DIR does not exist: $ECR_CREDENTIAL_HELPER_DIR" >&2
        exit 1
    fi
    export PATH="$PATH:$ECR_CREDENTIAL_HELPER_DIR"
fi

for command_name in aws docker python; do
    command -v "$command_name" >/dev/null 2>&1 || {
        echo "ERROR: Required command not found: $command_name" >&2
        exit 1
    }
done

# ==========================================
# Verify AWS identity
# ==========================================

echo "=== Checking AWS identity ==="
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text --region "$AWS_REGION")"

if [[ "$ACCOUNT_ID" != "$EXPECTED_ACCOUNT_ID" ]]; then
    echo "ERROR: AWS account mismatch. Expected $EXPECTED_ACCOUNT_ID, got $ACCOUNT_ID." >&2
    echo "Set EXPECTED_ACCOUNT_ID explicitly only when deploying to another intended account." >&2
    exit 1
fi

echo "AWS Account: $ACCOUNT_ID"
echo "AWS Region:  $AWS_REGION"
if [[ -n "${AWS_PROFILE:-}" ]]; then
    echo "AWS Profile: $AWS_PROFILE"
else
    echo "AWS Profile: AWS CLI default credential chain"
fi

# ==========================================
# Verify ECR Credential Helper
# ==========================================

echo
echo "=== Checking ECR Credential Helper ==="
command -v docker-credential-ecr-login >/dev/null 2>&1 || {
    echo "ERROR: docker-credential-ecr-login was not found on PATH." >&2
    echo "Install the Amazon ECR Docker Credential Helper and add it to PATH." >&2
    echo "Alternatively, set ECR_CREDENTIAL_HELPER_DIR to its installation directory." >&2
    exit 1
}
docker-credential-ecr-login -v

# ==========================================
# Configure Docker credential helper
# ==========================================

ECR_REGISTRY="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
DOCKER_CONFIG_DIR="${DOCKER_CONFIG:-$HOME/.docker}"
mkdir -p "$DOCKER_CONFIG_DIR"

python - "$DOCKER_CONFIG_DIR/config.json" "$ECR_REGISTRY" <<'PY'
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
registry = sys.argv[2]

config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
config.setdefault("credHelpers", {})[registry] = "ecr-login"
config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
print("ECR Credential Helper configured for:", registry)
PY

# ==========================================
# Verify ECR repository
# ==========================================

echo
echo "=== Checking ECR Repository ==="
aws ecr describe-repositories \
    --repository-names "$REPOSITORY_NAME" \
    --region "$AWS_REGION" \
    --output table

# ==========================================
# Build and tag
# ==========================================

echo
echo "=== Building Docker Image ==="
docker build --platform linux/amd64 --provenance=false -t "$LOCAL_IMAGE" .

REPOSITORY_URI="${ECR_REGISTRY}/${REPOSITORY_NAME}"
REMOTE_IMAGE="${REPOSITORY_URI}:${REMOTE_TAG}"

echo
echo "=== Tagging Docker Image ==="
docker tag "$LOCAL_IMAGE" "$REMOTE_IMAGE"

# ==========================================
# Push
# ==========================================

echo
echo "=== Pushing Image to Amazon ECR ==="
docker push "$REMOTE_IMAGE"

# ==========================================
# Verify published image
# ==========================================

echo
echo "=== Verifying ECR Image ==="
aws ecr describe-images \
    --repository-name "$REPOSITORY_NAME" \
    --image-ids "imageTag=${REMOTE_TAG}" \
    --region "$AWS_REGION" \
    --query 'imageDetails[0].{Tags:imageTags,Digest:imageDigest,Size:imageSizeInBytes}' \
    --output table

echo
echo "======================================"
echo "ECR Image Published Successfully!"
echo "$REMOTE_IMAGE"
echo "======================================"
