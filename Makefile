all: build

TESTPACKAGES=simu det/vsmc det/vsmc/model domain/gridworld domain/gridworld/render
PACKAGES=$(TESTPACKGES) det/vsmc/model/ad

GO=go

fmt:
	go fmt ./...

build: test
	go build ./domain/gridworld/cmd/detgw/

test: det/vsmc/model/ad/model.go
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done

det/vsmc/model/ad/model.go: det/vsmc/model/model.go
	deriv det/vsmc/model

gridworld:
	go build $<

clean:
	rm -f det/vsmc/model/ad/*.go
