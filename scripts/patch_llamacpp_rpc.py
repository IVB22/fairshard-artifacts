"""ADR-030 (Mode B): let llama.cpp's RPC backend use Unix sockets, applied to the llama-cpp-python source before it is
built (scripts/ci/install_llamacpp.sh).

Why: the sandbox refuses every internet socket - the seccomp filter allows only AF_UNIX, and the network namespace has
no usable loopback - while ggml-rpc speaks TCP only. With this patch an endpoint "unix:/path/to.sock" is a filesystem
Unix socket, which both isolation modes allow. Outside the sandbox the provider agent bridges such sockets to the
other machines of a split over the private mesh (ADR-030). TCP endpoints behave exactly as before.

The patch also exports ggml_backend_rpc_unix_sockets() (returns 1 where Unix sockets work), so FairShard can tell a
patched build from any other (shared/inference/llamacpp_rpc.py).

The server's tensor cache (a lender's layers seen before, filed under the FNV-1a hash of their bytes) is made safe to
fill and to trust (FairShard 0.3.5): a layer is written whole under a temporary name and then renamed, so a write cut
short (a full disk, a file-size limit, a stop mid-write) is never filed under a hash; a cached layer is used only if
its bytes still hash to its name; and ggml_backend_rpc_tensor_hash() is exported, so a lender can fill its cache from
its own verified copy of the model and the head sends only hashes over the network.

rpc3 (FairShard 0.3.7): layers from 1 MiB (not 10 MiB) go by hash - a 32B model's attention K/V matrices (~240 MB for
half the model) no longer cross a slow link at every load, for one extra round trip each - and
ggml_backend_rpc_hash_threshold() is exported, so a lender files exactly the layers a head will ask for.

Every replacement must match exactly once, so a change in the pinned source fails the build instead of producing a
half-patched library. Running it twice is a no-op.
  python scripts/ci/patch_llamacpp_rpc.py <llama-cpp-python source dir>"""
import pathlib
import sys

MARKER = "FAIRSHARD-RPC-UNIX"
RPC = "vendor/llama.cpp/ggml/src/ggml-rpc/ggml-rpc.cpp"
TRANSPORT = "vendor/llama.cpp/ggml/src/ggml-rpc/transport.cpp"
HEADER = "vendor/llama.cpp/ggml/include/ggml-rpc.h"

EDITS = {
    HEADER: [(
        "GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);\n",
        "GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);\n"
        f"// {MARKER}: 1 where an endpoint may be \"unix:/path\" (a filesystem Unix socket)\n"
        "GGML_BACKEND_API int ggml_backend_rpc_unix_sockets(void);\n"
        "// the name a server's tensor cache files a layer under: FNV-1a 64 of its bytes\n"
        "GGML_BACKEND_API uint64_t ggml_backend_rpc_tensor_hash(const void * data, size_t size);\n"
        "// layers bigger than this go by hash (a head sends the hash first; a server caches them)\n"
        "GGML_BACKEND_API size_t ggml_backend_rpc_hash_threshold(void);\n",
    )],
    RPC: [(
        "const size_t HASH_THRESHOLD = 10 * 1024 * 1024;\n",
        f"const size_t HASH_THRESHOLD = 1 * 1024 * 1024;  // {MARKER}: rpc3, was 10 MiB\n",
    ), (
        "static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {\n",
        "static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {\n"
        f"    // {MARKER}: \"unix:/path\" is a Unix socket (port -1); the FairShard sandbox allows no internet sockets\n"
        "    if (endpoint.rfind(\"unix:\", 0) == 0) {\n"
        "        host = endpoint.substr(5);\n"
        "        port = -1;\n"
        "        return !host.empty();\n"
        "    }\n",
    ), (
        "    if (!parse_endpoint(ranks[0].endpoint, host0, port0)) {\n",
        f"    if (!parse_endpoint(ranks[0].endpoint, host0, port0) || port0 < 0) {{  // {MARKER}: no comm over unix\n",
    ), (
        "ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {\n",
        f"int ggml_backend_rpc_unix_sockets(void) {{  // {MARKER}\n"
        "#ifdef _WIN32\n"
        "    return 0;\n"
        "#else\n"
        "    return 1;\n"
        "#endif\n"
        "}\n\n"
        f"uint64_t ggml_backend_rpc_tensor_hash(const void * data, size_t size) {{  // {MARKER}\n"
        "    return fnv_hash((const uint8_t *) data, size);\n"
        "}\n\n"
        f"size_t ggml_backend_rpc_hash_threshold(void) {{  // {MARKER}\n"
        "    return HASH_THRESHOLD;\n"
        "}\n\n"
        "ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {\n",
    ), (
        "        fs::path cache_file = fs::path(cache_dir) / hash_str;\n"
        "        std::ofstream ofs(cache_file, std::ios::binary);\n"
        "        ofs.write((const char *)data.data(), size);\n"
        "        LOG_INFO(\"[%s] saved to '%s'\\n\", __func__, cache_file.string().c_str());\n",
        "        fs::path cache_file = fs::path(cache_dir) / hash_str;\n"
        f"        // {MARKER}: written whole under a temporary name, then renamed - a layer cut short is never filed\n"
        "        fs::path tmp_file = cache_file;\n"
        "        tmp_file += \".tmp\";\n"
        "        {\n"
        "            std::ofstream ofs(tmp_file, std::ios::binary | std::ios::trunc);\n"
        "            ofs.write((const char *)data.data(), size);\n"
        "            ofs.close();\n"
        "            std::error_code ec;\n"
        "            if (ofs.good()) {\n"
        "                fs::rename(tmp_file, cache_file, ec);\n"
        "            }\n"
        "            if (!ofs.good() || ec) {\n"
        "                fs::remove(tmp_file, ec);\n"
        "                LOG_ERROR(\"[%s] could not save '%s'\\n\", __func__, cache_file.string().c_str());\n"
        "            } else {\n"
        "                LOG_INFO(\"[%s] saved to '%s'\\n\", __func__, cache_file.string().c_str());\n"
        "            }\n"
        "        }\n",
    ), (
        "    data.resize(size);\n"
        "    ifs.read((char *)data.data(), size);\n"
        "    return true;\n"
        "}\n",
        "    data.resize(size);\n"
        "    ifs.read((char *)data.data(), size);\n"
        f"    // {MARKER}: a cached layer is used only if its bytes still hash to the name it is filed under\n"
        "    if (!ifs || fnv_hash(data.data(), size) != hash) {\n"
        "        LOG_ERROR(\"[%s] '%s' is damaged; removed\\n\", __func__, cache_file.string().c_str());\n"
        "        ifs.close();\n"
        "        fs::remove(cache_file, ec);\n"
        "        data.clear();\n"
        "        return false;\n"
        "    }\n"
        "    return true;\n"
        "}\n",
    )],
    TRANSPORT: [(
        "#  include <netinet/tcp.h>\n",
        "#  include <netinet/tcp.h>\n"
        f"#  include <sys/un.h>     // {MARKER}\n"
        "#  include <sys/stat.h>\n",
    ), (
        "static bool set_reuse_addr(sockfd_t sockfd) {\n",
        f"// {MARKER}: Unix sockets (endpoint \"unix:/path\", parsed to port -1)\n"
        "static bool is_unix_socket(sockfd_t sockfd) {\n"
        "#ifdef _WIN32\n"
        "    (void) sockfd;\n"
        "    return false;\n"
        "#else\n"
        "    struct sockaddr_storage ss;\n"
        "    socklen_t len = sizeof(ss);\n"
        "    return getsockname(sockfd, (struct sockaddr *) &ss, &len) == 0 && ss.ss_family == AF_UNIX;\n"
        "#endif\n"
        "}\n\n"
        "#ifndef _WIN32\n"
        "static bool unix_address(const char * path, struct sockaddr_un & addr) {\n"
        "    if (strlen(path) == 0 || strlen(path) >= sizeof(addr.sun_path)) {\n"
        "        LOG_ERROR(\"Unix socket path is empty or too long: %s\\n\", path);\n"
        "        return false;\n"
        "    }\n"
        "    memset(&addr, 0, sizeof(addr));\n"
        "    addr.sun_family = AF_UNIX;\n"
        "    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);\n"
        "    return true;\n"
        "}\n"
        "#endif\n\n"
        "static bool set_reuse_addr(sockfd_t sockfd) {\n",
    ), (
        "    if (!set_no_delay(client_socket_fd)) {\n"
        "        LOG_ERROR(\"Failed to set TCP_NODELAY\\n\");\n"
        "        return nullptr;\n"
        "    }\n"
        "    LOG_DBG(\"[%s] accepted client connection\\n\", __func__);\n",
        f"    if (!is_unix_socket(client_socket_fd) && !set_no_delay(client_socket_fd)) {{  // {MARKER}\n"
        "        LOG_ERROR(\"Failed to set TCP_NODELAY\\n\");\n"
        "        return nullptr;\n"
        "    }\n"
        "    LOG_DBG(\"[%s] accepted client connection\\n\", __func__);\n",
    ), (
        "socket_ptr socket_t::create_server(const char * host, int port) {\n"
        "    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);\n",
        "socket_ptr socket_t::create_server(const char * host, int port) {\n"
        f"    if (port < 0) {{  // {MARKER}: host is the socket path\n"
        "#ifdef _WIN32\n"
        "        LOG_ERROR(\"Unix sockets are not supported on Windows\\n\");\n"
        "        return nullptr;\n"
        "#else\n"
        "        struct sockaddr_un addr;\n"
        "        if (!unix_address(host, addr)) {\n"
        "            return nullptr;\n"
        "        }\n"
        "        struct stat st;\n"
        "        if (lstat(host, &st) == 0 && S_ISSOCK(st.st_mode)) {\n"
        "            unlink(host);                         // a stale socket of an earlier server\n"
        "        }\n"
        "        auto ufd = socket(AF_UNIX, SOCK_STREAM, 0);\n"
        "        if (!is_valid_fd(ufd)) {\n"
        "            return nullptr;\n"
        "        }\n"
        "        if (bind(ufd, (struct sockaddr *) &addr, sizeof(addr)) < 0 || listen(ufd, 1) < 0) {\n"
        "            close(ufd);\n"
        "            return nullptr;\n"
        "        }\n"
        "        LOG_DBG(\"[%s] listening on unix:%s\\n\", __func__, host);\n"
        "        return socket_ptr(new socket_t(std::make_unique<impl>(ufd)));\n"
        "#endif\n"
        "    }\n"
        "    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);\n",
    ), (
        "socket_ptr socket_t::connect(const char * host, int port) {\n"
        "    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);\n",
        "socket_ptr socket_t::connect(const char * host, int port) {\n"
        f"    if (port < 0) {{  // {MARKER}: host is the socket path\n"
        "#ifdef _WIN32\n"
        "        LOG_ERROR(\"Unix sockets are not supported on Windows\\n\");\n"
        "        return nullptr;\n"
        "#else\n"
        "        struct sockaddr_un addr;\n"
        "        if (!unix_address(host, addr)) {\n"
        "            return nullptr;\n"
        "        }\n"
        "        auto ufd = socket(AF_UNIX, SOCK_STREAM, 0);\n"
        "        if (!is_valid_fd(ufd)) {\n"
        "            return nullptr;\n"
        "        }\n"
        "        if (::connect(ufd, (struct sockaddr *) &addr, sizeof(addr)) < 0) {\n"
        "            close(ufd);\n"
        "            return nullptr;\n"
        "        }\n"
        "        LOG_DBG(\"[%s] connected to unix:%s\\n\", __func__, host);\n"
        "        return socket_ptr(new socket_t(std::make_unique<impl>(ufd)));\n"
        "#endif\n"
        "    }\n"
        "    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);\n",
    )],
}


def patch(src: pathlib.Path) -> list[str]:
    """Apply every edit (all files checked before any is written); returns the files changed."""
    texts = {rel: (src / rel).read_text(encoding="utf-8") for rel in EDITS}
    if all(MARKER in t for t in texts.values()):
        return []
    out = {}
    for rel, edits in EDITS.items():
        t = texts[rel]
        if MARKER in t:
            raise SystemExit(f"{rel} is partly patched already; start from a clean source")
        for old, new in edits:
            if t.count(old) != 1:
                raise SystemExit(f"{rel}: expected exactly one match, found {t.count(old)}: {old.splitlines()[0]!r}")
            t = t.replace(old, new)
        out[rel] = t
    for rel, t in out.items():
        (src / rel).write_text(t, encoding="utf-8", newline="\n")
    return sorted(out)


if __name__ == "__main__":
    changed = patch(pathlib.Path(sys.argv[1]))
    print(f"[llama.cpp] RPC Unix-socket patch: {'applied to ' + ', '.join(changed) if changed else 'already applied'}")
