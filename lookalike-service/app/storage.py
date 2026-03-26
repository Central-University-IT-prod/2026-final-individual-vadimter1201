"Обёртка для работы с S3/MinIO во всех runtime-путях."

from __future__ import annotations

from typing import List, Optional

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

class S3Storage:
    "Минимальная обёртка MinIO/S3 для API и фонового пайплайна."

    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str = "us-east-1",
    ) -> None:
        self.bucket = bucket
        self.s3 = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(signature_version="s3v4"),
            region_name=region,
        )
        self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self.s3.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.s3.create_bucket(Bucket=self.bucket)

    def exists(self, key: str) -> bool:
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def read_text(self, key: str, encoding: str = "utf-8") -> str:
        obj = self.s3.get_object(Bucket=self.bucket, Key=key)
        data = obj["Body"].read()
        return data.decode(encoding, errors="replace")

    def write_text(self, key: str, text: str, encoding: str = "utf-8") -> None:
        payload = text.encode(encoding)
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=payload)

    def list(self, prefix: str) -> List[str]:
        keys: List[str] = []
        continuation: Optional[str] = None

        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": prefix, "MaxKeys": 1000}
            if continuation:
                kwargs["ContinuationToken"] = continuation
            response = self.s3.list_objects_v2(**kwargs)
            for item in response.get("Contents", []) or []:
                keys.append(item["Key"])
            if response.get("IsTruncated"):
                continuation = response.get("NextContinuationToken")
                continue
            break

        return keys
