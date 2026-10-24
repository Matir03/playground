#!/bin/bash
# The self-play tree server for the web viewer (Vite proxies /treeapi here).
cd /home/matir/playground
exec ./target/release/minions-engine steps-tree-serve --dir data/models/minions/steps/trees --addr 127.0.0.1:7106
