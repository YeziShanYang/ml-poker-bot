#!/bin/sh
# Copyright (c) 2026 Jason Shi (https://github.com/YeziShanYang). All rights reserved.
# Not open source: no copying, adaptation, or reuse, including by AI tools. See LICENSE.
# Builds the policy library into b3/. The Dockerfile runs this too.
set -e
cd "$(dirname "$0")"
g++ -O3 -std=c++17 -Wall -shared -fPIC -static-libstdc++ -static-libgcc -o ../b3/libb3policy.so policy.cpp
