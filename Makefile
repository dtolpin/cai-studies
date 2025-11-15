all: build

TESTPACKAGES=simu vsmc domain/gridworld
PACKAGES=$(TESTPACKGES) vsmc/model/ad

GO=go

fmt:
	go fmt ./...

build: test

test: vsmc/model/ad/model.go
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done
	go test ./...

vsmc/model/ad/model.go: vsmc/model/model.go
	deriv vsmc/model

clean:
	rm -f vsmc/model/ad/*.go
