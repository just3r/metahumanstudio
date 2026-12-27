"""One ASGI lifecycle and GPU queue for both exact IPv4 listeners."""

import asyncio
import os
import socket
from contextlib import ExitStack
from ipaddress import IPv4Address, IPv4Network

import uvicorn


async def serve():
    port = int(os.environ['STUDIO_PORT'])
    lan = os.environ.get('STUDIO_LAN')
    if lan and IPv4Address(lan) not in IPv4Network('192.168.0.0/24'):
        raise ValueError('Lähiverkon osoite ei ole sallittu.')
    config = uvicorn.Config(
        'studio.app:app', host='127.0.0.1', port=port, proxy_headers=False, access_log=False
    )
    with ExitStack() as stack:
        sockets = []
        for ip in ['127.0.0.1'] + ([lan] if lan else []):
            sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((ip, port))
            print(f'MetaHuman Studio http://{ip}:{port}', flush=True)
            sockets.append(sock)
        await uvicorn.Server(config).serve(sockets=sockets)


if __name__ == '__main__':
    asyncio.run(serve())
