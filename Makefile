all: build

TESTPACKAGES=simu vsmc vsmc/model domain/gridworld domain/gridworld/render
PACKAGES=$(TESTPACKGES) vsmc/model/ad

GO=go

fmt:
	go fmt ./...

build: test
	go build domain/gridworld/cmd/gridworld.go

test: vsmc/model/ad/model.go
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done

vsmc/model/ad/model.go: vsmc/model/model.go
	deriv vsmc/model

gridworld:
	go build $<

clean:
	rm -f vsmc/model/ad/*.go
