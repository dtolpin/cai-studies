all: build

TESTPACKAGES=simu \
	vsmc vsmc/model vsmc/trace \
	sto/vsmc sto/vsmc/model sto/vsmc/trace \
	domain/gridworld domain/gridworld/render \
	domain/advising
PACKAGES=$(TESTPACKGES) vsmc/model/ad

.PHONY: fmt build test clean

GO=go

fmt:
	go fmt ./...

build: test
	go build ./domain/gridworld/cmd/gw/
	go build ./domain/gridworld/cmd/stogw/
	go build ./domain/gridworld/cmd/mergw/
	go build ./domain/advising/cmd/aa/

test: vsmc/model/ad/model.go sto/vsmc/model/ad/model.go
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done

vsmc/model/ad/model.go: vsmc/model/model.go
	deriv vsmc/model

sto/vsmc/model/ad/model.go: sto/vsmc/model/model.go
	deriv sto/vsmc/model

clean:
	rm -f vsmc/model/ad/*.go sto/vsmc/model/ad/*.go
