all: build

TESTPACKAGES=simu \
	det/vsmc det/vsmc/model det/vsmc/trace \
	sto/vsmc sto/vsmc/model sto/vsmc/trace \
	domain/gridworld domain/gridworld/render
PACKAGES=$(TESTPACKGES) det/vsmc/model/ad

GO=go

fmt:
	go fmt ./...

build: test
	go build ./domain/gridworld/cmd/detgw/
	go build ./domain/gridworld/cmd/stogw/

test: det/vsmc/model/ad/model.go sto/vsmc/model/ad/model.go
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done

det/vsmc/model/ad/model.go: det/vsmc/model/model.go
	deriv det/vsmc/model

sto/vsmc/model/ad/model.go: sto/vsmc/model/model.go
	deriv sto/vsmc/model

gridworld:
	go build $<

clean:
	rm -f det/vsmc/model/ad/*.go
