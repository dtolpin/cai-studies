all: build

TESTPACKAGES=simu \
	vsmc vsmc/model vsmc/trace \
	domain/gridworld domain/gridworld/render \
	domain/advising \
    domain/tireworld \
    domain/blackjack
PACKAGES=$(TESTPACKAGES) vsmc/model/ad

.PHONY: fmt build test clean

GO=go

fmt:
	go fmt ./...

build: test
	go build ./domain/blackjack/cmd/bj/
	go build ./domain/tireworld/cmd/tw/
	go build ./domain/advising/cmd/aa/
	go build ./domain/gridworld/cmd/gw/
	go build ./domain/gridworld/cmd/mergw/

test: vsmc/model/ad/model.go 
	for package in $(TESTPACKAGES); do $(GO) test ./$$package; done

vsmc/model/ad/model.go: vsmc/model/model.go
	deriv vsmc/model

suppl: suppl.zip

suppl.zip:
	-rm suppl.zip
	zip -r suppl mppi/

clean:
	rm -f vsmc/model/ad/*.go
