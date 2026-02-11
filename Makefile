all: build

TESTPACKAGES=simu \
	vsmc vsmc/model vsmc/trace \
	domain/gridworld domain/gridworld/render \
	domain/advising \
    domain/tireworld 
PACKAGES=$(TESTPACKAGES) vsmc/model/ad

.PHONY: fmt build test clean

GO=go

fmt:
	go fmt ./...

build: test
	go build ./domain/gridworld/cmd/gw/
	go build ./domain/gridworld/cmd/mergw/
	go build ./domain/advising/cmd/aa/
	go build ./domain/tireworld/cmd/tw/

test: vsmc/model/ad/model.go 
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done

vsmc/model/ad/model.go: vsmc/model/model.go
	deriv vsmc/model

clean:
	rm -f vsmc/model/ad/*.go
