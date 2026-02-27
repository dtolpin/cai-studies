all: build

TESTPACKAGES=simu \
	vsmc vsmc/model vsmc/trace \
	domain/gridworld domain/gridworld/render \
	domain/advising \
    domain/tireworld \
    domain/blackjack
PACKAGES=$(TESTPACKAGES) vsmc/model/ad

.PHONY: build test

GO=go

build: test
	go build ./domain/blackjack/cmd/bj/
	go build ./domain/tireworld/cmd/tw/
	go build ./domain/advising/cmd/aa/
	go build ./domain/gridworld/cmd/gw/
	go build ./domain/gridworld/cmd/mergw/

test:
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done
