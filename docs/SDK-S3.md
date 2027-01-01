# Read a remote FQ archive on S3 · S3 随机读取

For an authorized object, pass a **configured** client implementing the
[S3 GetObject interface](https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/get_object.html).
The caller controls authorization, region, retry policy and socket timeouts.
FugueQuant never creates an AWS client or searches for credentials. The
client remains open. Each returned body stream is closed by the reader.

授权对象需要调用方传入已配置的客户端。SDK 不搜索凭据、不创建 AWS 客户端。
区域、权限、超时和重试由客户端控制。SDK 关闭每个响应流，客户端仍归调用方。

```python
import fuguequant as fq

def read_one(client, uri, key, trusted_group_sha256):
    with fq.open(uri, s3_client=client) as reader:
        print(reader.s3_version_id, reader.http)
        group = reader.read_group(key, 0, expected_sha256=trusted_group_sha256)
        print(reader.http)
        return group
```

Omitting `s3_client` selects unsigned, public HTTPS access. Set the actual
bucket region, which defaults to `us-east-1`. The CLI supports this public
mode. Replace the example URI and region with your own.

```shell
fq inspect s3://example-bucket/path/model.fq --s3-region eu-west-2
fq plan s3://example-bucket/path/model.fq --s3-region eu-west-2 --s3-version-id 7
```

## Request contract

- Use a general-purpose AWS bucket name and a UTF-8 key. Percent-encode
  reserved key characters once. Empty, dot and parent path components are
  rejected. Pass `s3_version_id` separately. Unsigned requests use a
  [regional HTTPS endpoint](https://docs.aws.amazon.com/AmazonS3/latest/userguide/VirtualHosting.html).
  For other S3-compatible services, inject the configured client.
- Opening reads the 16-byte prefix and the directory. A group request
  retrieves only its packet extent, including any padding. Responses require
  HTTP 206, matching byte ranges, stable total size and a quoted strong
  ETag. The injected client must also supply a matching ContentLength and
  a readable, closable Body. A failed client call never triggers public access.
- After the first response the client receives
  [IfMatch](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html)
  on every range. An explicit version or one returned by the client is
  pinned for subsequent calls. The client must have permission for versioned
  reads in that case. Anonymous HTTPS pins a requested version in the URL
  and compares returned ETags. It does not discover a version ID.
- `reader.http` counts successful range requests and response body bytes.
  The low-level `fuguequant.s3.S3RangeReader` accepts up to 64 MiB per read,
  split into requests of at most 8 MiB. An ETag is an opaque consistency
  check. For integrity, use a trusted group digest or full archive digest.
  `fq.verify` and `fq.open(..., expected_sha256=...)` read the whole archive.

省略客户端时只做匿名 HTTPS 读取，CLI 也采用此方式。打开时读取 16 字节前缀和目录，
随后按需读取分组。服务器忽略范围、总长度变化或 ETag 不一致都会中止。指定版本或
客户端返回版本时，后续请求沿用该版本，可能需要版本读取权限。组摘要只核对指定分组，
整包摘要和 `fq.verify` 会读取整份归档。`reader.http` 记录成功的范围请求数和响应体字节。

The offline suite uses an in-memory client and a stub HTTPS transport.
It exercises the CLI, direct group reads, version changes, short or long
bodies, and digest verification. No live bucket or AWS authorization was tested.

```shell
python -B -X utf8 -m unittest -v tests.test_sdk_s3
```
